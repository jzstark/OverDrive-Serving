"""Decision-value/cost search. Only queried observations enter models."""
import random
from statistics import mean, variance
import numpy as np
from structure_search import basis, predict, rectangles


def estimated_costs(candidates, observed, groups):
    x=basis(candidates,groups);index={c.key:i for i,c in enumerate(candidates)}
    ix=[index[k] for k in observed];xs=x[ix]
    costs=np.array([observed[k]['cost_s'] for k in observed]);costs=np.maximum(costs,1e-9)
    y=np.log(costs);reg=np.eye(x.shape[1])*.1;reg[0,0]=.001
    beta=np.linalg.solve(xs.T@xs+reg,xs.T@y)
    values=np.exp(np.clip(x@beta,np.log(min(costs)),np.log(max(costs))))
    return {c.key:float(v) for c,v in zip(candidates,values)}


def search(candidates,reference,budget,query,groups,seed=0,correct=True,cost_aware=True,
           guard=True,absolute_tolerance=None,repeat_limit=1):
    if budget<1 or not candidates or repeat_limit<1:raise ValueError('positive budget/catalog/repeats required')
    by_key={c.key:c for c in candidates}
    if reference not in by_key:raise ValueError('missing reference')
    initial=[list(g) for g in groups];groups=[list(g) for g in groups]
    order=list(by_key);random.Random(seed).shuffle(order);rank={k:i for i,k in enumerate(order)}
    samples={};observed={};trace=[];events=[];processed=set();incumbent=None;repeat_count=0
    def se(key):
        xs=[r['loss'] for r in samples[key]]
        return (variance(xs)/len(xs))**.5 if len(xs)>1 else 0.
    def tolerance():
        return absolute_tolerance if absolute_tolerance is not None else .02*observed[incumbent or reference]['loss']
    def observe(key,reason,estimate=None,cost_estimate=None):
        nonlocal incumbent
        repeat=len(samples.get(key,[]));row=dict(query(key,repeat))
        if not np.isfinite(row['loss']) or row['loss']<0 or not np.isfinite(row['cost_s']) or row['cost_s']<0:
            raise ValueError('finite nonnegative observation required')
        samples.setdefault(key,[]).append(row)
        observed[key]=dict(loss=mean(r['loss'] for r in samples[key]),
                          cost_s=mean(r['cost_s'] for r in samples[key]),
                          qualified=all(r['qualified'] for r in samples[key]))
        eligible=[k for k,r in observed.items() if r['qualified']]
        best=min(eligible,key=lambda k:observed[k]['loss']) if eligible else None
        previous=incumbent
        if incumbent not in eligible:incumbent=best
        elif best is not None and best!=incumbent:
            gain=observed[incumbent]['loss']-observed[best]['loss']
            band=tolerance()+2*(se(incumbent)**2+se(best)**2)**.5 if guard else 0.
            if gain>band:incumbent=best
            else:events.append(dict(kind='defer_near_tie',step=len(trace)+1,candidate=best,incumbent=incumbent,gain=gain,band=band))
        trace.append(dict(key=key,repeat=repeat,reason=reason,prediction=estimate,predicted_cost_s=cost_estimate,
                          selected=incumbent,previous=previous,**row))
    observe(reference,'reference')
    scale=max(observed[reference]['loss'],1e-6)
    while len(trace)<budget:
        tol=tolerance()
        if correct:
            for rect in rectangles(candidates,observed,groups):
                marker=tuple(rect['keys'])
                if marker in processed:continue
                band=max(.03*scale,2*tol,2*sum(se(k)**2 for k in rect['keys'])**.5)
                relevant=incumbent is None or any(observed[k]['qualified'] and observed[k]['loss']<=observed[incumbent]['loss']+tol for k in rect['keys'])
                if rect['effect']>band and relevant:
                    axes=set(rect['axes']);before=[g[:] for g in groups]
                    merged=sorted(set().union(*(set(g) for g in groups if set(g)&axes)))
                    groups=[g for g in groups if not set(g)&axes]+[merged];processed.add(marker)
                    events.append(dict(kind='merge_and_reopen',step=len(trace),before=before,after=[g[:] for g in groups],band=band,**rect))
        # Real repeats are a separate oracle capability, disabled for two-block replay.
        if guard and incumbent is not None and repeat_count<budget//4 and repeat_limit>1:
            close=[k for k,r in observed.items() if k!=incumbent and r['qualified'] and
                   abs(r['loss']-observed[incumbent]['loss'])<=tol+2*(se(k)**2+se(incumbent)**2)**.5]
            pending={k for c in close for k in (incumbent,c) if len(samples[k])<min(2,repeat_limit)}
            if pending:
                key=min(pending,key=lambda k:(len(samples[k]),observed[k]['cost_s'],rank[k]))
                observe(key,'confirm_near_tie');repeat_count+=1;continue
        remaining=[c for c in candidates if c.key not in observed]
        if not remaining:break
        predictions=predict(candidates,observed,groups,scale)
        costs=estimated_costs(candidates,observed,initial) if cost_aware else {c.key:1. for c in candidates}
        anchor=observed[incumbent or reference]['loss']
        improvements={c.key:max(0.,anchor-scale*(predictions[c.key][0]-.1*predictions[c.key][1])) for c in remaining}
        has_gain=any(improvements.values())
        def priority(c):
            value=improvements[c.key] if has_gain else .1*scale*predictions[c.key][1]
            return (-value/costs[c.key],rank[c.key])
        chosen=min(remaining,key=priority)
        observe(chosen.key,'value_per_cost' if has_gain else 'uncertainty_per_cost',
                predictions[chosen.key][0]*scale,costs[chosen.key])
    return dict(selected=incumbent,trace=trace,events=events,initial_groups=initial,final_groups=groups,
                cost_s=sum(r['cost_s'] for r in trace),hard_pruned=[],repeat_queries=repeat_count)
