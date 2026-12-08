"""Incremental strict-risk development checks; exact prefix-count rejection.

The callback owns paid native references/process receipts for each segment.
G2 evidence remains a separate 32-group domain and cannot qualify an incumbent.
"""
from copy import deepcopy
from decimal import Decimal
import math
from pathlib import Path

from g4_delivery_campaign import classify
from h4_safeauto_data import read, save

SEGMENTS=(32,96,128)


def event_limit(alpha,n=256):
    if str(alpha) not in ('0.01','0.025'):raise ValueError('registered strict risks are 1% and 2.5%')
    return int(Decimal(str(alpha))*n)


def risk_weights(alpha):
    event_limit(alpha)
    return [w*.05/float(alpha) for w in (0.,.25,1.,4.)]


def split_specs(full_spec):
    ids=full_spec['sample_ids']
    if len(ids)!=256 or len(set(ids))!=256:raise ValueError('256 unique development IDs required')
    rows={str(r['id']):r for r in read(full_spec['conversation'])}
    specs=[];offset=0
    for n in SEGMENTS:
        spec=deepcopy(full_spec);spec['sample_ids']=ids[offset:offset+n]
        videos={v for sid in spec['sample_ids'] for v in rows[sid]['video']}
        spec['video_files']={v:full_spec['video_files'][v] for v in sorted(videos)}
        spec['source']=f'H4 disjoint development segment [{offset},{offset+n})'
        specs.append(spec);offset+=n
    return specs


def attribution(events,checked_ids,profile_ids):
    """An unknown attribution is distinct from an observed zero event."""
    events=set(events);checked=set(checked_ids);known=set(profile_ids)
    if not events<=checked:raise ValueError('events outside measured inputs')
    return dict(profile_event_ids=sorted(events&known),extra_event_ids=sorted(events-known),
                extra_checked_ids=sorted(checked-known),
                attribution_unknown_ids=sorted(checked-known),
                profile_unchecked_ids=sorted(known-checked),
                meaning='Only profile-domain IDs have measured per-layer attribution; extra IDs are joint observations')


def screen(candidate,alpha,specs,call,remaining,prior=()):
    """call(stage,candidate,remaining_s) returns an actual paid oracle row.

    prior contains completed segment rows for this exact candidate. The runner
    validates execution identity and accounts their full cost outside this call.
    """
    if tuple(len(s['sample_ids']) for s in specs)!=SEGMENTS:raise ValueError('expected disjoint 32/96/128 specs')
    full=[sid for spec in specs for sid in spec['sample_ids']]
    if len(set(full))!=256:raise ValueError('development segments overlap')
    limit=event_limit(alpha);events=set();checked=[];rows=[];weighted_loss=0.
    old={r['stage']:r['row'] for r in prior}
    if len(old)!=len(prior) or any(stage not in range(3) for stage in old):raise ValueError('duplicate or unknown prior stage')
    status='incomplete';reason='not_all_stages_checked'
    for stage,spec in enumerate(specs):
        if stage in old:
            row=old[stage]
            if row.get('candidate')!=candidate:raise ValueError('prior stage belongs to another candidate')
        else:
            allowance=remaining()
            if allowance<=0:reason='budget_exhausted';break
            row=call(stage,candidate,allowance)
        rows.append(dict(stage=stage,row=row))
        gate=classify(row)
        if gate not in ('qualified','quality_failed'):
            status=gate;reason=gate;break
        ids=spec['sample_ids'];current=row.get('event_ids')
        if (set(row['replay'])!=set(ids) or not isinstance(current,list)
                or len(current)!=len(set(current)) or not set(current)<=set(ids)):
            raise ValueError('incomplete or foreign segment event/replay IDs')
        if not math.isfinite(row['loss']) or row['loss']<=0:raise ValueError('invalid segment loss')
        checked.extend(ids);events.update(current);weighted_loss+=len(ids)*row['loss']
        if len(events)>limit:
            status='quality_failed';reason='observed_count_exceeds_final_256_budget';break
    else:
        status='qualified';reason='complete_256_gate_passed'
    return dict(candidate=deepcopy(candidate),alpha=str(alpha),status=status,qualified=status=='qualified',
        final_population=256,allowed_events=limit,checked_ids=checked,unchecked_ids=[sid for sid in full if sid not in checked],
        event_ids=sorted(events),event_count=len(events),loss=weighted_loss/256 if len(checked)==256 else None,
        prefix_loss=weighted_loss/len(checked) if checked else None,stages=rows,reason=reason,
        attribution=attribution(events,checked,specs[0]['sample_ids']))


def write_segments(full_spec,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    specs=split_specs(read(full_spec));paths=[]
    for stage,spec in enumerate(specs):
        path=out/f'dev_segment_{stage}_{len(spec["sample_ids"])}.json';save(path,spec);paths.append(str(path))
    return paths
