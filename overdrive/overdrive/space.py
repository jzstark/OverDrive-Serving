"""Configuration space: tools instantiated on the spec's structure, bounded by the backend.

Without declared factors, OverDrive takes the largest space the tools and the
backend allow: every tool on every stage it applies to, with every setting the
backend realizes. Only two kinds of reasons remove part of it:

* applicability -- a tool rule whose premise fails (e.g. scale precomputation
  without quantized weights) removes exactly the combinations it covers;
* equivalence   -- combinations that build the same implementation are merged
  (e.g. a speculation window is inactive without speculation).

A declared factor or constraint may narrow the space only if one of these
reasons implies it; any other narrowing is reported and not applied. A failed
run removes nothing: it is recorded against its configuration only.

The space is never enumerated: SafeAuto's per-layer precision is 32 three-valued
factors, and configurations are drawn from them on demand.
"""
import itertools
from dataclasses import dataclass
from math import prod

from .analyzer import analyze


@dataclass(frozen=True)
class Factor:
    key: str
    tool: str
    choices: tuple          # first choice = the original program
    stages: tuple
    contract: str           # 'exact' or 'numeric'


# ---------------------------------------------------------------- tools
class Tool:
    name = None
    contract = 'numeric'

    def factors(self, spec, backend):
        return []

    def canonical(self, config):
        return config

    def requires(self, config):
        """Applicability: return a reason if `config` violates this tool's premise."""
        return None


def _choices(backend, key, universe):
    allowed = [c for c in backend.settings.get(key, ()) if c in universe]
    return tuple(allowed) if len(allowed) > 1 else None


class Precision(Tool):
    """Weight precision of every stage that reads deployment weights."""
    name = 'precision'
    universe = ('native', 'bf16', 'fp16', 'fp8', 'nf4', 'fp4')

    def factors(self, spec, backend):
        stages = tuple(s['id'] for s in spec['stages']
                       if any(spec['values'].get(v, {}).get('scope') == 'deployment' and v == 'weights'
                              for v in s['reads']))
        choices = _choices(backend, 'precision', self.universe)
        if not stages or not choices:
            return []
        layered = tuple(s['id'] for s in spec['stages'] if s['id'] in stages and s.get('layers'))
        stages = layered or stages          # the declared layers are what the precision tool changes
        layers = max((s.get('layers', 0) for s in spec['stages'] if s['id'] in stages), default=0)
        if 'precision' in backend.per_layer and layers:
            return [Factor(f'precision.L{i}', self.name, choices, stages, 'numeric') for i in range(layers)]
        return [Factor('precision', self.name, choices, stages, 'numeric')]


class TemplatePrefill(Tool):
    """Prefill a declared output prefix instead of decoding it token by token."""
    name = 'template'

    def factors(self, spec, backend):
        out = []
        for v, info in spec['values'].items():
            target = info.get('prefix_of')
            if not target or info.get('scope') != 'deployment' or target not in spec['observable_outputs']:
                continue
            stages = tuple(s['id'] for s in spec['stages'] if v in s['reads'] or target in s['outputs'])
            choices = _choices(backend, 'template', (0, 1))
            if choices:
                out.append(Factor('template', self.name, choices, stages, 'numeric'))
        return out


class NgramSpeculation(Tool):
    """n-gram speculative decoding on a token-scope stage that produces an observable."""
    name = 'ngram'

    def factors(self, spec, backend):
        stages = tuple(s['id'] for s in spec['stages']
                       if s['scope'] == 'token' and set(s['outputs']) & set(spec['observable_outputs']))
        spec_choices = _choices(backend, 'spec', (0, 2, 4, 8, 16))
        window = _choices(backend, 'window', ('2_4', '4_8'))
        if not stages or not spec_choices:
            return []
        out = [Factor('spec', self.name, spec_choices, stages, 'numeric')]
        if window:
            out.append(Factor('window', self.name, window, stages, 'numeric'))
        return out

    def canonical(self, config):
        if config.get('spec') == 0 and 'window' in config:
            config = dict(config, window=self.window_default)
        return config

    window_default = '2_4'


def _decisions(spec, kind):
    from .analyzer import analyze
    return [d for d in analyze(spec)['decisions'] if d['kind'] == kind]


class VisualReuse(Tool):
    """Compute visual features once per request when the analyzer derives Reuse for the encoder."""
    name = 'feature'
    contract = 'exact'

    def factors(self, spec, backend):
        stages = tuple(d['stage'] for d in _decisions(spec, 'reuse')
                       if 'weights' in next(s for s in spec['stages'] if s['id'] == d['stage'])['reads'])
        choices = _choices(backend, 'feature', (0, 1))
        return [Factor('feature', self.name, choices, stages, 'exact')] if stages and choices else []


class PrefixKV(Tool):
    """Reuse the KV of a matched embedding prefix across questions (guarded prefix reuse)."""
    name = 'prefix'

    def factors(self, spec, backend):
        stages = tuple(d['stage'] for d in _decisions(spec, 'guarded_prefix_reuse'))
        choices = _choices(backend, 'prefix', (0, 1))
        return [Factor('prefix', self.name, choices, stages, 'numeric')] if stages and choices else []


class ScalePrecompute(Tool):
    """Compute quantization scales once (Hoist) instead of per token; needs quantized weights."""
    name = 'scales'

    def factors(self, spec, backend):
        stages = tuple(d['stage'] for d in _decisions(spec, 'hoist'))
        decode = tuple(s['id'] for s in spec['stages'] if s['scope'] == 'token' and 'weights' in s['reads'])
        choices = _choices(backend, 'scales', (0, 1))
        return [Factor('scales', self.name, choices, stages + decode, 'exact')] if stages and choices else []

    def requires(self, config):
        if not config.get('scales'):
            return None
        quantized = {v for k, v in config.items() if k.startswith('precision') and v in ('nf4', 'fp4')}
        if not quantized:
            return 'scale precomputation needs quantized weights'
        if len(quantized) > 1:
            return 'scale precomputation needs one quantized format'
        return None


class GraphReplay(Tool):
    """Static decode buffers, optionally replayed as a CUDA graph, on the token-scope decoder."""
    name = 'graph'

    def factors(self, spec, backend):
        stages = tuple(s['id'] for s in spec['stages'] if s['scope'] == 'token' and 'weights' in s['reads'])
        choices = _choices(backend, 'graph', ('native', 'static', 'graph'))
        return [Factor('graph', self.name, choices, stages, 'numeric')] if stages and choices else []


class GuardedInit(Tool):
    """Run a setup stage once per deployment when the analyzer derives guarded initialization."""
    name = 'init'
    contract = 'exact'

    def factors(self, spec, backend):
        stages = tuple(d['stage'] for d in _decisions(spec, 'guarded_initialization'))
        choices = _choices(backend, 'init', (0, 1))
        return [Factor('init', self.name, choices, stages, 'exact')] if stages and choices else []


class ParallelItems(Tool):
    """Run a stateless CPU stage over the items of its input (e.g. cameras) on worker threads."""
    name = 'workers'
    contract = 'exact'

    def factors(self, spec, backend):
        out = []
        for s in spec['stages']:
            items = [spec['values'][v]['items'] for v in s['reads'] if spec['values'].get(v, {}).get('items')]
            if s.get('resources') != ['cpu'] or s.get('writes') or not items:
                continue
            choices = _choices(backend, 'workers', tuple(range(0, max(items) + 1)))
            if choices:
                out.append(Factor('workers', self.name, choices, (s['id'],), 'exact'))
        return out[:1]


class Compile(Tool):
    """Compile the frame-scope GPU stages that read weights (graph capture of the whole region)."""
    name = 'compile'

    def factors(self, spec, backend):
        stages = tuple(s['id'] for s in spec['stages'] if s['scope'] != 'token' and 'weights' in s['reads']
                       and 'gpu' in s.get('resources', ()))
        if hasattr(backend, 'compile_stages'):
            stages = tuple(s for s in stages if s in backend.compile_stages)
        choices = _choices(backend, 'compile', (0, 1))
        return [Factor('compile', self.name, choices, stages, 'numeric')] if stages and choices else []


class DecodeKV(Tool):
    """Keep the KV of earlier tokens when the analyzer derives frame reuse for a token-scope stage."""
    name = 'kv'
    contract = 'exact'

    def factors(self, spec, backend):
        token = {s['id'] for s in spec['stages'] if s['scope'] == 'token'}
        stages = tuple(d['stage'] for d in _decisions(spec, 'reuse') if d['stage'] in token)
        choices = _choices(backend, 'kv', (0, 1))
        return [Factor('kv', self.name, choices, stages, 'exact')] if stages and choices else []


class DeleteUnused(Tool):
    """Delete a stage whose outputs nothing consumes or observes (analyzer: delete)."""
    name = 'unused'
    contract = 'exact'

    def factors(self, spec, backend):
        stages = tuple(d['stage'] for d in _decisions(spec, 'delete'))
        if hasattr(backend, 'unused_stages'):
            stages = tuple(s for s in stages if s in backend.unused_stages)
        choices = _choices(backend, 'unused', (0, 1))
        return [Factor('unused', self.name, choices, stages, 'exact')] if stages and choices else []


def _decoder_body(spec):
    """Token-scope stages that read weights and whose outputs other stages consume."""
    used = {v for s in spec['stages'] for v in s['reads']}
    return tuple(s['id'] for s in spec['stages'] if s['scope'] == 'token' and 'weights' in s['reads']
                 and set(s['outputs']) & used)


class FusedLoRA(Tool):
    """Add each low-rank adapter's delta to its base projection in one fused epilogue."""
    name = 'lora'
    contract = 'exact'

    def factors(self, spec, backend):
        stages = _decoder_body(spec)
        choices = _choices(backend, 'lora', (0, 1))
        return [Factor('lora', self.name, choices, stages, 'exact')] if stages and choices else []


class PackedProjections(Tool):
    """Run projections that read the same input (q/k/v, gate/up) as one GEMM."""
    name = 'packed'

    def factors(self, spec, backend):
        stages = _decoder_body(spec)
        choices = _choices(backend, 'packed', (0, 1))
        return [Factor('packed', self.name, choices, stages, 'numeric')] if stages and choices else []


class CachedPositions(Tool):
    """Interpolate an encoder's position embedding once per input size (deployment-scope reuse)."""
    name = 'position'
    contract = 'exact'

    def factors(self, spec, backend):
        produced = {v for s in spec['stages'] for v in s['outputs']}
        stages = tuple(s['id'] for s in spec['stages'] if 'weights' in s['reads'] and all(
            spec['values'].get(v, {}).get('scope') == 'frame' and v not in produced
            for v in s['reads'] if v != 'weights'))          # an encoder of the frame's own inputs
        choices = _choices(backend, 'position', (0, 1))
        return [Factor('position', self.name, choices, stages, 'exact')] if stages and choices else []


TOOLS = (Precision(), TemplatePrefill(), NgramSpeculation(), VisualReuse(), PrefixKV(), ScalePrecompute(),
         GraphReplay(), GuardedInit(), ParallelItems(), Compile(), DecodeKV(), DeleteUnused(),
         FusedLoRA(), PackedProjections(), CachedPositions())


# ---------------------------------------------------------------- space
class Space:
    def __init__(self, factors, tools=TOOLS, report=None):
        self.factors = list(factors)
        self.by_key = {f.key: f for f in self.factors}
        self.tools = tools
        self.report = report or []
        self.failures = {}

    # -- construction --
    @classmethod
    def build(cls, spec, backend, tools=TOOLS):
        analyze(spec)                              # well-formedness first
        factors = [f for t in tools for f in t.factors(spec, backend)]
        space = cls(factors, tools)
        space.needs = dict(getattr(backend, 'needs', {}))
        space._apply_declarations(spec)
        return space

    def _apply_declarations(self, spec):
        for declared in spec.get('factors', []):
            f = self.by_key.get(declared['key'])
            if f is None:
                self.report.append(dict(declared=declared, applied=False,
                                        reason='no tool generates this factor on this backend'))
                continue
            keep = tuple(c for c in f.choices if c in declared.get('choices', f.choices))
            dropped = [c for c in f.choices if c not in keep]
            unjustified = [c for c in dropped if not self._implied_drop(f.key, c)]
            if unjustified:
                self.report.append(dict(declared=declared, applied=False,
                                        reason=f'no applicability or equivalence rule removes {unjustified}'))
            elif dropped:
                self.report.append(dict(declared=declared, applied=True, reason='implied by tool rules'))
        for c in spec.get('constraints', []):
            ok = self._implied_constraint(c)
            self.report.append(dict(declared=c, applied=ok,
                                    reason='implied by tool rules' if ok else
                                    'not implied by an applicability or equivalence rule'))
        # Applied declarations are implied by the rules, so the space is unchanged.

    def _implied_drop(self, key, choice):
        cfg = dict(self.original(), **{key: choice})
        return self.reasons(cfg) != [] or self.canonical(cfg) != cfg

    def _implied_constraint(self, c):
        keys = sorted(set(c['when']) | set(c['require']))
        if any(k not in self.by_key for k in keys):
            return False
        for values in itertools.product(*(self.by_key[k].choices for k in keys)):
            cfg = dict(self.original(), **dict(zip(keys, values)))
            if all(cfg[k] in v for k, v in c['when'].items()) and not all(
                    cfg[k] in v for k, v in c['require'].items()):
                if not self.reasons(cfg) and self.canonical(cfg) == cfg:
                    return False
        return True

    # -- queries --
    def original(self):
        return {f.key: f.choices[0] for f in self.factors}

    def canonical(self, config):
        for t in self.tools:
            config = t.canonical(config)
        return config

    def reasons(self, config):
        out = [r for t in self.tools for r in [t.requires(config)] if r]
        orig = self.original()
        for key, (other, allowed) in getattr(self, 'needs', {}).items():
            if key in config and config[key] != orig[key] and config.get(other) not in allowed:
                out.append(f'the backend realizes {key} only with {other} in {allowed}')
        return out

    def legal(self, config):
        return not self.reasons(config)

    def declared_size(self):
        return prod(len(f.choices) for f in self.factors)

    @staticmethod
    def key(config):
        return ','.join(f'{k}={config[k]}' for k in sorted(config))

    def contract(self, config):
        orig = self.original()
        return 'numeric' if any(config[k] != orig[k] and self.by_key[k].contract == 'numeric'
                                for k in config) else 'exact'

    def groups(self):
        """Factors that touch a common stage form a group (union-find on stages)."""
        parent = {f.key: f.key for f in self.factors}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        by_stage = {}
        for f in self.factors:
            for s in f.stages:
                by_stage.setdefault(s, []).append(f.key)
        for keys in by_stage.values():
            for k in keys[1:]:
                parent[find(k)] = find(keys[0])
        out = {}
        for f in self.factors:
            out.setdefault(find(f.key), []).append(f.key)
        return list(out.values())

    def combos(self, keys, base, limit=4096):
        """Legal, distinct configurations that change only `keys` from `base`.

        Ordered by how many factors differ from `base`; generated lazily. A group
        whose product exceeds `limit` is searched factor by factor instead.
        """
        size = prod(len(self.by_key[k].choices) for k in keys)
        if size > limit:
            yield from self._coordinate(keys, base)
            return
        seen = {self.key(self.canonical(dict(base)))}
        rows = []
        for values in itertools.product(*(self.by_key[k].choices for k in keys)):
            cfg = self.canonical(dict(base, **dict(zip(keys, values))))
            k = self.key(cfg)
            if k in seen or not self.legal(cfg):
                continue
            seen.add(k)
            rows.append((sum(cfg[x] != base[x] for x in keys), k, cfg))
        for _, _, cfg in sorted(rows, key=lambda r: (r[0], r[1])):
            yield cfg

    def _coordinate(self, keys, base):
        seen = {self.key(base)}
        for k in keys:
            for c in self.by_key[k].choices:
                cfg = self.canonical(dict(base, **{k: c}))
                if self.key(cfg) not in seen and self.legal(cfg):
                    seen.add(self.key(cfg))
                    yield cfg

    # -- failures stay with the configuration that failed --
    def record_failure(self, config, conditions, kind):
        self.failures.setdefault(self.key(config), []).append(dict(conditions=conditions, kind=kind))

    def failed(self, config, conditions):
        return any(f['conditions'] == conditions for f in self.failures.get(self.key(config), []))
