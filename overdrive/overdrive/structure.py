"""Structure-guided search (paper §4.2), on a space generated on demand.

Factors that touch a common stage form a group and are searched together. The
grouping is an approximation, so the search checks it: once two factors from
different groups have all four corners measured (neither changed t0, each alone
ta and tb, both tab), it merges their groups if tab differs from ta + tb - t0 by
more than 3 % of the original program's latency. Every third query completes a
missing corner or probes across groups; the others go to the candidate with the
lowest estimate from a ridge fit on group-pattern indicators.

A group too large to enumerate, such as per-layer precision, is searched by the
layerwise search: single-layer changes from a measured parent, estimates that
add their latency shifts and count each development input once over the union
of inputs the changed layers affect, a beam of 16 at risk weights 0, 0.25, 1
and 4, and repair of a failing configuration by restoring one or two of the four
changed layers whose own changes overlap the failing inputs most.
"""
import itertools
import random

THRESHOLD = 0.03
BEAM = 16
RISK_WEIGHTS = (0.0, 0.25, 1.0, 4.0)


def _ridge(rows, features, lam=0.1):
    """Least squares with a ridge on all but the intercept; tiny dense solver (no numpy)."""
    n = len(features)
    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for x, y in rows:
        for i in range(n):
            if x[i]:
                b[i] += x[i] * y
                for j in range(n):
                    a[i][j] += x[i] * x[j]
    for i in range(n):
        a[i][i] += lam if i else 1e-3
    # Gauss-Jordan
    m = [r[:] + [b[i]] for i, r in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c] or 1e-12
        m[c] = [v / piv for v in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c])]
    return [m[i][n] for i in range(n)]


class StructureSearch:
    def __init__(self, space, evaluator, inputs, frames, budget, log=print, seed=0,
                 large_group=4096, probes=64):
        self.space, self.ev, self.inputs, self.frames = space, evaluator, inputs, frames
        self.budget, self.log, self.rng = budget, log, random.Random(seed)
        self.large_group, self.probes = large_group, probes
        self.conditions = dict(inputs=str(inputs), frames=list(frames))
        # Per-layer factors of one tool form a block. Grouped search treats a block as one node whose
        # choice sets every layer alike; the layerwise search then varies the layers one by one.
        self.blocks = {}
        for f in space.factors:
            head, sep, tail = f.key.rpartition('.L')
            if sep and tail.isdigit():
                self.blocks.setdefault(head + '.*', []).append(f.key)
        self.node_of = {k: b for b, ks in self.blocks.items() for k in ks}
        self.groups = self._node_groups()
        self.initial_groups = [g[:] for g in self.groups]
        self.observed = {}           # key -> row
        self.events = []
        self.used_rectangles = set()

    # ---------------- nodes: factors, with per-layer blocks collapsed
    def _node(self, key):
        return self.node_of.get(key, key)

    def _node_groups(self):
        nodes = {}
        for f in self.space.factors:
            nodes.setdefault(self._node(f.key), set()).update(f.stages)
        parent = {n: n for n in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        names = list(nodes)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if nodes[a] & nodes[b]:
                    parent[find(b)] = find(a)
        out = {}
        for n in names:
            out.setdefault(find(n), []).append(n)
        return [sorted(g) for g in out.values()]

    def node_choices(self, node):
        keys = self.blocks.get(node, [node])
        return self.space.by_key[keys[0]].choices

    def node_value(self, cfg, node):
        if node in self.blocks:
            vals = {cfg[k] for k in self.blocks[node]}
            return vals.pop() if len(vals) == 1 else 'mixed'
        return cfg[node]

    def set_node(self, cfg, node, value):
        for k in self.blocks.get(node, [node]):
            cfg[k] = value
        return cfg

    # ---------------- measurement
    def measure(self, cfg, reason):
        from .search import passes
        key = self.space.key(cfg)
        row = self.ev.measure(cfg, self.inputs, self.frames)
        row.update(reason=reason, contract=self.space.contract(cfg))
        if row['status'] != 'ok':
            self.space.record_failure(cfg, self.conditions, row['failure']['kind'])
            row['passed'] = False
            self.log(f"query {self.ev.queries} [{reason}] {key}: failed ({row['failure']['kind']})")
        else:
            row['deviations'], row['passed'] = passes(self.space, self.ev, row, self.reference)
            self.log(f"query {self.ev.queries} [{reason}] {key}: {row['latency_ms']:.1f} ms, "
                     f"{'pass' if row['passed'] else 'deviates on ' + str(row['deviations'])}")
        self.observed[key] = row
        return row

    def latency(self, key):
        r = self.observed.get(key)
        return r['latency_ms'] if r and r['status'] == 'ok' else None

    def incumbent(self):
        ok = [r for r in self.observed.values() if r['passed']]
        return min(ok, key=lambda r: r['latency_ms'])

    def group_of(self, k):
        node = self._node(k)
        return next(i for i, g in enumerate(self.groups) if node in g)

    # ---------------- the interaction check
    def rectangles(self):
        rows = []
        items = [(k, r) for k, r in self.observed.items() if r['status'] == 'ok']
        for (ka, ra), (kb, rb) in itertools.combinations(items, 2):
            a, b = ra['theta'], rb['theta']
            axes = [f for f in a if a[f] != b[f]]
            if len(axes) != 2 or self.group_of(axes[0]) == self.group_of(axes[1]):
                continue
            c, d = dict(a, **{axes[0]: b[axes[0]]}), dict(a, **{axes[1]: b[axes[1]]})
            kc, kd = self.space.key(self.space.canonical(c)), self.space.key(self.space.canonical(d))
            lc, ld = self.latency(kc), self.latency(kd)
            if lc is None or ld is None:
                continue
            keys = tuple(sorted((ka, kb, kc, kd)))
            effect = abs(ra['latency_ms'] + rb['latency_ms'] - lc - ld)
            rows.append(dict(axes=axes, keys=list(keys), effect=effect))
        return rows

    def missing_corners(self):
        out = []
        items = [r for r in self.observed.values() if r['status'] == 'ok']
        for ra, rb in itertools.combinations(items, 2):
            a, b = ra['theta'], rb['theta']
            axes = [f for f in a if a[f] != b[f]]
            if len(axes) != 2 or self.group_of(axes[0]) == self.group_of(axes[1]):
                continue
            for corner in (dict(a, **{axes[0]: b[axes[0]]}), dict(a, **{axes[1]: b[axes[1]]})):
                corner = self.space.canonical(corner)
                k = self.space.key(corner)
                if k not in self.observed and self.space.legal(corner) and \
                        not self.space.failed(corner, self.conditions):
                    out.append(corner)
        return out

    def check_groups(self):
        scale = max(self.reference['latency_ms'], 1e-6)
        for rect in self.rectangles():
            marker = tuple(rect['keys'])
            if marker in self.used_rectangles:
                continue
            self.used_rectangles.add(marker)
            if rect['effect'] > THRESHOLD * scale:
                hit = {self.group_of(f) for f in rect['axes']}
                merged = sorted(set().union(*(self.groups[i] for i in hit)))
                before = [g[:] for g in self.groups]
                self.groups = [g for i, g in enumerate(self.groups) if i not in hit] + [merged]
                self.events.append(dict(step=self.ev.queries, kind='merge', before=before,
                                        after=[g[:] for g in self.groups], **rect))
                self.log(f"merge groups {[before[i] for i in hit]}: |Δ|={rect['effect']:.1f} ms")

    # ---------------- estimates
    def features(self, cfg):
        x = [1.0]
        for g in self.groups:
            pattern = tuple(self.node_value(cfg, n) for n in g)
            for p in self._patterns[tuple(g)]:
                x.append(1.0 if pattern == p else 0.0)
        return x

    def estimates(self, pool):
        self._patterns = {}
        for g in self.groups:
            seen = []
            for r in self.observed.values():
                if r['status'] == 'ok':
                    p = tuple(self.node_value(r['theta'], n) for n in g)
                    if p not in seen and p != tuple(self.node_value(self.space.original(), n) for n in g):
                        seen.append(p)
            self._patterns[tuple(g)] = seen
        rows = [(self.features(r['theta']), r['latency_ms'] / self.reference['latency_ms'])
                for r in self.observed.values() if r['status'] == 'ok']
        beta = _ridge(rows, self.features(self.reference['theta']))
        return [sum(w * v for w, v in zip(beta, self.features(c))) for c in pool]

    # ---------------- candidate pools
    def local_pool(self, base):
        out, seen = [], set(self.observed)
        for g in self.groups:
            if self._size(g) > self.large_group:
                continue
            for values in itertools.product(*(self.node_choices(n) for n in g)):
                cfg = dict(base)
                for n, v in zip(g, values):
                    self.set_node(cfg, n, v)
                cfg = self.space.canonical(cfg)
                k = self.space.key(cfg)
                if k in seen or not self.space.legal(cfg) or self.space.failed(cfg, self.conditions):
                    continue
                seen.add(k)
                out.append(cfg)
        return out

    def global_pool(self):
        out = []
        for _ in range(self.probes):
            cfg = self.space.canonical({f.key: self.rng.choice(f.choices) for f in self.space.factors})
            if self.space.legal(cfg) and self.space.key(cfg) not in self.observed:
                out.append(cfg)
        return out

    def _size(self, g):
        n = 1
        for node in g:
            n *= len(self.node_choices(node))
        return n

    # ---------------- main loop
    def run(self, shortlist=3):
        self.reference = self.ev.measure(self.space.original(), self.inputs, self.frames)
        if self.reference['status'] != 'ok':
            raise RuntimeError(f"the original program failed: {self.reference.get('failure')}")
        self.reference.update(passed=True, deviations=[], contract='exact', reason='reference')
        self.observed[self.space.key(self.reference['theta'])] = self.reference
        self.log(f"groups {self.groups}; original: {self.reference['latency_ms']:.1f} ms")
        large = [g for g in self.groups if self._size(g) > self.large_group]
        layered = bool(large or self.blocks)   # random probes across per-layer factors waste queries
        reserve = sum(len(ks) * (len(self.node_choices(b)) - 1) + 2 * BEAM for b, ks in self.blocks.items())
        reserve = min(reserve, max(0, (self.budget - self.ev.queries) // 2))
        while self.ev.queries < self.budget - reserve:
            self.check_groups()
            base = self.incumbent()['theta']
            step = self.ev.queries
            pool, reason = self.local_pool(base), 'local'
            if step % 3 == 0:
                corners = self.missing_corners()
                if corners:
                    pool, reason = corners, 'corner'
                elif not layered:
                    pool, reason = self.global_pool(), 'probe'
            if not pool and not layered:
                pool, reason = self.global_pool(), 'probe'
            if not pool:
                break               # small groups exhausted; the large groups go to the layerwise search
            est = self.estimates(pool)
            cfg = min(zip(est, range(len(pool)), pool))[2]
            self.measure(cfg, reason)
        for keys in list(self.blocks.values()) + [sorted(k for n in g for k in self.blocks.get(n, [n]))
                                                  for g in large]:
            if self.ev.queries >= self.budget:
                break
            Layerwise(self, keys).run()
        rows = [r for r in self.observed.values() if r['passed'] and r is not self.reference]
        frozen = [r['theta'] for r in sorted(rows, key=lambda r: r['latency_ms'])[:shortlist]]
        return dict(reference=self.reference, history=list(self.observed.values()), shortlist=frozen,
                    queries=self.ev.queries, initial_groups=self.initial_groups,
                    final_groups=self.groups, events=self.events)


class Layerwise:
    """Search one large group of per-layer factors from a measured parent."""

    def __init__(self, search, keys):
        self.s, self.keys = search, keys

    def run(self):
        s, space = self.s, self.s.space
        parent = s.incumbent()
        base = parent['theta']
        n = len(s.frames)
        singles = {}                                    # (layer, setting) -> (delta_ms, deviating set)
        for k in self.keys:
            for c in space.by_key[k].choices:
                if c == base[k] or s.ev.queries >= s.budget:
                    continue
                cfg = space.canonical(dict(base, **{k: c}))
                if not space.legal(cfg):
                    continue
                row = s.observed.get(space.key(cfg)) or s.measure(cfg, 'layer')
                if row['status'] == 'ok':
                    singles[(k, c)] = (row['latency_ms'] - parent['latency_ms'], set(row.get('deviations', [])))
        scale = max(s.reference['latency_ms'], 1e-6)
        ranked = []
        for w in RISK_WEIGHTS:
            score = lambda t: t[1] + w * scale * len(t[2]) / max(n, 1)
            beam = [((), 0.0, frozenset())]
            for _ in range(len(self.keys)):
                grown = {}
                for changes, delta, dev in beam:
                    used = {k for k, _ in changes}
                    for (k, c), (d, v) in singles.items():
                        if k not in used:
                            new = tuple(sorted(changes + ((k, c),)))
                            grown.setdefault(new, (new, delta + d, dev | v))
                if not grown:
                    break
                beam = sorted(grown.values(), key=lambda t: (score(t), t[0]))[:BEAM]
                ranked.extend((w, t) for t in beam)
        seen = set()
        # measure the best estimate of each risk weight in turn, then the second of each, and so on
        per_weight = {w: sorted((t for v, t in ranked if v == w),
                                key=lambda t, w=w: (t[1] + w * scale * len(t[2]) / max(n, 1), t[0]))
                      for w in RISK_WEIGHTS}
        order = [t for row in itertools.zip_longest(*per_weight.values()) for t in row if t is not None]
        for changes, delta, dev in order:
            if s.ev.queries >= s.budget:
                break
            cfg = space.canonical(dict(base, **dict(changes)))
            key = space.key(cfg)
            if key in seen or key in s.observed or not space.legal(cfg):
                continue
            seen.add(key)
            row = s.measure(cfg, 'layer-combo')
            if row['status'] == 'ok' and not row['passed']:
                self.repair(base, changes, set(row['deviations']), singles)

    def repair(self, base, changes, failing, singles):
        s, space = self.s, self.s.space
        overlap = sorted(changes, key=lambda kc: -len(singles[kc][1] & failing))[:4]
        for r in (1, 2):
            for restore in itertools.combinations(overlap, r):
                if s.ev.queries >= s.budget:
                    return
                kept = dict(c for c in changes if c not in restore)
                cfg = space.canonical(dict(base, **kept))
                if space.key(cfg) in s.observed or not space.legal(cfg):
                    continue
                row = s.measure(cfg, 'repair')
                if row['passed']:
                    return
