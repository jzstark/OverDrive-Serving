"""Conditional scope factors with paid rectangle checks and reversible locality.

No workload names or unqueried performance are inputs. Scores model latency even
when a complete candidate fails its behavioral gate. Only checked candidates win.
"""
from collections import defaultdict
from itertools import combinations
import random
import numpy as np


def decomposition(program):
    keys=[f['key'] for f in program['factors']]
    sets={tuple(i for i,f in enumerate(program['factors']) if s['id'] in f['stages'])
          for s in program['stages']}
    for c in program.get('constraints',[]):
        sets.add(tuple(i for i,k in enumerate(keys) if k in set(c['when'])|set(c['require'])))
    sets.discard(())
    multi=[set(g) for g in sets if len(g)>1]
    boundaries=[i for i in range(len(keys)) if sum(i in g for g in multi)>1]
    # Factors shared by several regions remain in every relevant local table.
    groups=[g for g in sorted(sets) if not any(set(g)<set(h) for h in sets)]
    return dict(groups=[list(g) for g in groups],boundaries=boundaries,
                source='stage footprints and applicability dependencies')


def basis(candidates, groups):
    columns=[np.ones(len(candidates))]
    for group in groups:
        patterns=list(dict.fromkeys(tuple(c.values[i] for i in group) for c in candidates))
        for pattern in patterns[1:]:
            columns.append(np.array([float(tuple(c.values[i] for i in group)==pattern) for c in candidates]))
    return np.array(columns).T


def predict(candidates, observed, groups, reference_loss):
    x=basis(candidates,groups);index={c.key:i for i,c in enumerate(candidates)}
    ix=[index[k] for k in observed];xs=x[ix]
    y=np.array([observed[k]['loss']/reference_loss for k in observed])
    reg=np.eye(x.shape[1])*.1;reg[0,0]=.001
    inv=np.linalg.inv(xs.T@xs+reg)
    beta=inv@xs.T@y
    means=x@beta
    bonus=np.sqrt(np.maximum(0,np.sum((x@inv)*x,axis=1)))
    return {c.key:(float(m),float(b)) for c,m,b in zip(candidates,means,bonus)}


def rectangles(candidates, observed, groups):
    """Only fully observed 2x2 slices can establish a measured interaction."""
    by_values={c.values:c.key for c in candidates};by_key={c.key:c for c in candidates}
    rows=[];seen=set();width=len(candidates[0].values)
    for ka,kb in combinations(observed,2):
        a,b=by_key[ka].values,by_key[kb].values
        axes=[i for i in range(width) if a[i]!=b[i]]
        if len(axes)!=2 or any(set(axes)<=set(g) for g in groups):continue
        i,j=axes;c=list(a);d=list(a);c[i]=b[i];d[j]=b[j]
        kc,kd=by_values.get(tuple(c)),by_values.get(tuple(d))
        if kc not in observed or kd not in observed:continue
        keys=tuple(sorted((ka,kb,kc,kd)))
        if keys in seen:continue
        seen.add(keys)
        delta=observed[ka]['loss']+observed[kb]['loss']-observed[kc]['loss']-observed[kd]['loss']
        rows.append(dict(axes=axes,keys=list(keys),effect=abs(delta)))
    return rows


def search(candidates,reference,budget,query,groups,seed=0,correct=True,threshold=.03):
    if budget<1 or not candidates:raise ValueError('nonempty budget/catalog required')
    by_key={c.key:c for c in candidates};width=len(candidates[0].values)
    if reference not in by_key or set(i for g in groups for i in g)!=set(range(width)):
        raise ValueError('reference and full factor coverage required')
    groups=[sorted(g) for g in groups]
    initial=[g[:] for g in groups]
    order=list(by_key);random.Random(seed).shuffle(order);rank={k:i for i,k in enumerate(order)}
    observed={};trace=[];events=[];used_rectangles=set()
    def observe(key,reason,estimate=None):
        row=dict(query(key,0))
        if row['loss'] is None or not np.isfinite(row['loss']) or row['loss']<0 or row['cost_s']<0:
            raise ValueError('finite nonnegative observation required')
        observed[key]=row
        trace.append(dict(key=key,repeat=0,reason=reason,prediction=estimate,**row))
    observe(reference,'reference')
    scale=max(observed[reference]['loss'],1e-6)
    while len(trace)<min(budget,len(candidates)):
        for rect in rectangles(candidates,observed,groups):
            marker=tuple(rect['keys'])
            if marker in used_rectangles:continue
            used_rectangles.add(marker)
            if correct and rect['effect']>threshold*scale:
                axes=set(rect['axes'])
                merged=sorted(set().union(*(set(g) for g in groups if set(g)&axes)))
                previous=[g[:] for g in groups]
                groups=[g for g in groups if not set(g)&axes]+[merged]
                events.append(dict(step=len(trace),kind='merge_and_reopen',before=previous,after=[g[:] for g in groups],**rect))
        predictions=predict(candidates,observed,groups,scale)
        eligible=[k for k in observed if observed[k]['qualified']]
        incumbent=min(eligible,key=lambda k:observed[k]['loss']) if eligible else reference
        anchor=by_key[incumbent]
        remaining=[c for c in candidates if c.key not in observed]
        def local(c):
            changed={i for i in range(width) if c.values[i]!=anchor.values[i]}
            return any(changed<=set(g) for g in groups)
        nearby=[c for c in remaining if local(c)]
        pool=nearby if nearby and len(trace)%3 else remaining
        reason='conditional_local' if pool is nearby else 'joint_probe'
        # On every third measurement, complete an unmeasured corner if available.
        if correct and len(trace)%3==0:
            missing=[]
            for c in remaining:
                hypothetical=dict(observed);hypothetical[c.key]=dict(loss=0.)
                rs=rectangles(candidates,hypothetical,groups)
                if any(c.key in r['keys'] for r in rs):missing.append(c)
            if missing:pool=missing;reason='rectangle_probe'
        chosen=min(pool,key=lambda c:(predictions[c.key][0]-.1*predictions[c.key][1],rank[c.key]))
        observe(chosen.key,reason,predictions[chosen.key][0]*scale)
    # A last observation can complete a rectangle; record it without another query.
    for rect in rectangles(candidates,observed,groups):
        if tuple(rect['keys']) not in used_rectangles and rect['effect']>threshold*scale:
            events.append(dict(step=len(trace),kind='terminal_interaction',**rect))
    eligible=[k for k in observed if observed[k]['qualified']]
    return dict(selected=min(eligible,key=lambda k:observed[k]['loss']) if eligible else None,
                trace=trace,events=events,initial_groups=initial,final_groups=groups,
                hard_pruned=[],cost_s=sum(r['cost_s'] for r in trace),
                deferred_reopened='locality is recomputed after merging; global probes retain all candidates')
