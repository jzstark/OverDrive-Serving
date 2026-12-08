"""CPU-only frame-program facts, scope rules and conditional tool catalogs.

Adapters declare dependencies/effects; this module derives candidate decisions.
Decisions license proposals under the listed premises, not output qualification.
"""
from itertools import combinations, product


def ancestors(program, scope):
    result = []
    while scope is not None:
        if scope in result:
            raise ValueError('scope cycle')
        result.append(scope)
        scope = program['scopes'][scope]
    return result


def validate(program):
    stages, values, states = (program[k] for k in ('stages', 'values', 'states'))
    ids = [s['id'] for s in stages]
    if len(ids) != len(set(ids)) or set(values) & set(states):
        raise ValueError('duplicate stage or value/state identity')
    known = set(values) | set(states)
    for scope in program['scopes']:
        ancestors(program, scope)
    for key, value in values.items():
        ancestors(program, value['scope'])
    for key, state in states.items():
        ancestors(program, state['scope'])
        if state['alias'] not in states:
            raise ValueError('unknown alias: '+key)
        if not set(state.get('future_readers', [])) <= set(ids):
            raise ValueError('unknown future reader')
    for s in stages:
        ancestors(program, s['scope'])
        if not set(s['reads']) <= known or not set(s['writes']) <= set(states):
            raise ValueError('unknown read/write: '+s['id'])
        if not set(s['outputs']) <= set(values):
            raise ValueError('unknown output')
        if not s['source'] or not isinstance(s['effects'], list):
            raise ValueError('source and explicit effects required')
    outputs = [v for s in stages for v in s['outputs']]
    if len(outputs) != len(set(outputs)):
        raise ValueError('multiple value producers; use explicit versions')
    if not set(program['observable_outputs']) <= set(values):
        raise ValueError('unknown observable')
    # Resolve every alias, including cycles, before analyzing effects.
    for state in states:
        canonical(program, state)
    visiting, done = set(), set()
    producers = {v:s for s in stages for v in s['outputs']}
    def visit(v):
        if v in visiting:
            raise ValueError('value cycle; recurrent edges must be states')
        if v in done or v not in producers:
            return
        visiting.add(v)
        for dep in producers[v]['reads']:
            visit(dep)
        visiting.remove(v); done.add(v)
    for v in values:
        visit(v)
    for factor in program.get('factors', []):
        if not set(factor['stages']) <= set(ids):
            raise ValueError('unknown factor stage')
    if len({f['key'] for f in program.get('factors', [])}) != len(program.get('factors', [])):
        raise ValueError('duplicate factor')
    for constraint in program.get('constraints', []):
        axes = {f['key']:f['choices'] for f in program['factors']}
        for branch in ('when', 'require'):
            for key, vals in constraint[branch].items():
                if key not in axes or not set(vals) <= set(axes[key]):
                    raise ValueError('unknown constraint choice')


def canonical(program, state):
    seen = set()
    while program['states'][state]['alias'] != state:
        if state in seen:
            raise ValueError('alias cycle')
        seen.add(state)
        state = program['states'][state]['alias']
    return state


def analyze(program):
    validate(program)
    stages = {s['id']:s for s in program['stages']}
    producers = {v:s['id'] for s in stages.values() for v in s['outputs']}
    consumers = {v:[] for v in program['values']}
    for s in stages.values():
        for v in s['reads']:
            if v in consumers:
                consumers[v].append(s['id'])
    future = {canonical(program, k) for k,s in program['states'].items() if s.get('future_readers') and s['scope'] in ('deployment', 'stream')}
    retained = {}
    for s in stages.values():
        hits = sorted({canonical(program, k) for k in s['writes']} & future)
        if hits:
            retained[s['id']] = ['writes future state '+k for k in hits]
    # Required effects retain their complete value-producing ancestry.
    changed = True
    while changed:
        changed = False
        for sid in list(retained):
            for v in stages[sid]['reads']:
                parent = producers.get(v)
                if parent is not None and parent not in retained:
                    retained[parent] = ['feeds '+sid+' through '+v]
                    changed = True
    decisions = []
    def emit(kind, stage, **fields):
        decisions.append(dict(kind=kind, stage=stage['id'], source=stage['source'], **fields))
    def stable(v, target):
        if v in program['states']:
            return False
        value = program['values'][v]
        if value['scope'] not in ancestors(program, target):
            return False
        if v not in producers:
            return True
        p = stages[producers[v]]
        if value.get('snapshot') and p['scope'] in ancestors(program, target):
            return True
        return (p['effects_complete'] and not p['effects'] and not p['writes']
                and all(stable(x, target) for x in p['reads']))
    for s in stages.values():
        pure = s['effects_complete'] and not s['effects'] and not s['writes']
        local = [k for k in s['writes'] if program['states'][k].get('future_readers')
                 and program['states'][k]['scope'] not in ('deployment', 'stream')]
        if local:
            emit('retain_within_scope', s, states=local,
                 reasons=['later consumers inside the current frame/request'])
        if s['id'] in retained:
            emit('retain_history', s, reasons=retained[s['id']])
        if not s['effects_complete']:
            emit('blocked', s, operation='reuse_or_omit', reasons=['unknown effects'])
        elif s['effects'] or s['writes']:
            emit('blocked', s, operation='generic_reuse', reasons=[
                'effects: '+','.join(s['effects']), 'writes: '+','.join(s['writes'])])
        unused = [v for v in s['outputs'] if not consumers[v] and v not in program['observable_outputs']]
        if pure and unused and (len(unused) == len(s['outputs']) or s.get('independent_outputs', False)):
            emit('delete', s, outputs=unused, reasons=['no consumer or observable sink'])
        if pure:
            targets = [scope for scope in ancestors(program, s['scope'])[1:]
                       if all(stable(v, scope) for v in s['reads'])]
            if targets:
                target = targets[-1]
                emit('hoist' if target == 'deployment' else 'reuse', s, target_scope=target,
                     dependencies=s['reads'], invalidation='dependency or execution identity change',
                     reasons=['inputs invariant in '+target, 'no writes or external effects'])
            if s['id'] not in retained:
                emit('optional_output_work', s, reasons=['no future-frame effect consumer'], omit_scope='frame',
                     premise='omit the whole unrequested output slice, not an intermediate consumer; couple input and numerical execution')
        elif (s['effects_complete'] and not s['effects'] and s['id'] not in retained
              and s['writes'] and all(program['states'][canonical(program,k)]['scope']
                                     in ancestors(program,s['scope'])
                                     and canonical(program,k) not in future for k in s['writes'])):
            # Explicit per-target reset is required for RNG/scratch mutations.
            if all(program['states'][canonical(program,k)].get('reset') == 'per_target'
                   for k in s['writes']):
                emit('optional_output_work', s, reasons=['only per-target reset state is written'],
                     omit_scope='frame', premise='omit the whole output slice; reset same target seed/scratch and preserve history commit')
        setup = s.get('idempotent_setup')
        if (setup and s['effects_complete'] and not s['effects']
                and s['writes'] == [setup['state']]
                and setup['key_inputs'] == s['reads']
                and all(stable(v, 'deployment') for v in s['reads'])
                and setup['initialization_order'] == 'before_consumers'
                and setup.get('guard_source')):
            emit('guarded_initialization', s, target_scope='deployment', guard=setup,
                 reasons=['fixed setup inputs; guard preserves repeated registration result'])
        prefix = s.get('prefix')
        if prefix:
            required = dict(evaluation='deterministic', attention='causal', positions='default_unpadded',
                            match='expanded_embeddings', cache_scope='request')
            if (s['effects_complete'] and not s['effects']
                    and all(prefix.get(k) == v for k,v in required.items())
                    and prefix.get('guard_source')):
                emit('guarded_prefix_reuse', s, guard=prefix,
                     contract_target='numeric', reasons=['reuse only matched prefix; check full candidate'])
            else:
                emit('blocked', s, operation='prefix_reuse', reasons=['incomplete prefix boundary contract'])
    # Theorem 3 premise: no kept stage may read a state written by a stage that is not kept.
    # Writers of such states lose their optional-output decision.
    outside = {}
    for s in stages.values():
        if s['id'] not in retained:
            for k in s['writes']:
                outside.setdefault(canonical(program, k), []).append(s['id'])
    for sid in retained:
        for k in stages[sid]['reads']:
            if k in program['states'] and canonical(program, k) in outside:
                for writer in outside[canonical(program, k)]:
                    before = len(decisions)
                    decisions[:] = [d for d in decisions
                                    if not (d['kind'] == 'optional_output_work' and d['stage'] == writer)]
                    if len(decisions) != before:
                        emit('blocked', stages[writer], operation='omit_output',
                             reasons=['kept stage '+sid+' reads '+canonical(program, k)+' written here'])
    return dict(program=program['name'], decisions=decisions,
                retained_stages=sorted(retained), consumers=consumers,
                qualification='unmeasured; rules generate candidates')


def instantiate(program):
    analysis = analyze(program)
    decisions = analysis['decisions']
    factors = program.get('factors', [])
    accepted, rejected = [], []
    for values in product(*(f['choices'] for f in factors)):
        options = dict(zip((f['key'] for f in factors), values))
        reasons = []
        for f, value in zip(factors, values):
            if value == f['choices'][0]:
                continue
            for need in f.get('requires_decisions', []):
                if not any(all(d.get(k) == v for k,v in need.items()) for d in decisions):
                    reasons.append(dict(type='applicability', factor=f['key'], missing=need))
        for c in program.get('constraints', []):
            if all(options[k] in vs for k,vs in c['when'].items()) and not all(
                    options[k] in vs for k,vs in c['require'].items()):
                reasons.append(dict(type=c['kind'], reason=c['reason']))
        row = dict(key='_'.join(map(str,values)) or 'native', values=list(values), options=options)
        (rejected if reasons else accepted).append(dict(row, reasons=reasons) if reasons else row)
    return dict(workload=program['name'], axes={f['key']:f['choices'] for f in factors},
                candidates=accepted, rejected=rejected, raw_count=len(accepted)+len(rejected),
                contract_targets={r['key']:('numeric' if any(f.get('contract_target') == 'numeric'
                    and r['options'][f['key']] != f['choices'][0] for f in factors) else 'exact_target')
                    for r in accepted},
                reference='_'.join(str(f['choices'][0]) for f in factors) or 'native')


def influence(program):
    """Structural connections are measurement hypotheses, not independence proofs."""
    stages = {s['id']:s for s in program['stages']}
    factors = program.get('factors', [])
    edges = []
    for a,b in combinations(factors, 2):
        shared_stages = sorted(set(a['stages']) & set(b['stages']))
        ra = {r for sid in a['stages'] for r in stages[sid]['resources']}
        rb = {r for sid in b['stages'] for r in stages[sid]['resources']}
        constraint = any(a['key'] in set(c['when'])|set(c['require']) and
                         b['key'] in set(c['when'])|set(c['require']) for c in program.get('constraints', []))
        edges.append(dict(factors=[a['key'],b['key']], shared_stages=shared_stages,
                          shared_resources=sorted(ra & rb), conditional_dependency=constraint,
                          strength='direct' if shared_stages or constraint else 'probe',
                          hard_independence=False))
    return edges
