"""Freeze an Agent-selected tool portfolio and audit a fresh finite target pool."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import secrets
import time
from statistics import mean
from toolbox_supervisor import run,save
from safeauto_certificate_batch import sha,ROOT
from analyze_interaction_matrix import checks,measured
from finite_population_certificate import upper_count
from interaction_spaces import validate


def read(p):return json.loads(p.read_text())


def prepare(root,out):
    out.mkdir()
    chosen=read(root/'agents/safeauto_guided_0/result.json')['curve'][-1]['selected']
    if chosen is None:raise ValueError('no selected candidate')
    catalog=read(root/'safeauto_space.json');lookup={r['key']:r for r in catalog['candidates']}
    a=lookup[chosen];opts=dict(a['options'],precision='fp16',scales=0);b=validate('safeauto',opts)
    portfolio=list(dict.fromkeys([a['key'],b['key']]))
    portfolio=[k for k in portfolio if k!=catalog['reference']]
    if not portfolio:
        save(out/'complete.json',dict(status='only_native_selected',epoch=time.time()))
        return None
    old=read(ROOT/'runs/streaming/safeauto_certificate_20261103/frozen.json')
    excluded=set(old['sampled_groups']);pool=[r for r in old['pool'] if r['group'] not in excluded]
    assert len(pool)==337
    seed=secrets.randbits(64);samples=random.Random(seed).sample(pool,299)
    spec=read(ROOT/'runs/streaming/safeauto_certificate_20261103/source/spec.json')
    spec['sample_ids']=[r['id'] for r in samples]
    videos={v for r in samples for v in r['videos']}
    spec['video_files']={v:dict(bytes=(Path(spec['upstream'])/v).stat().st_size,sha256=sha(Path(spec['upstream'])/v)) for v in sorted(videos)}
    spec['source']='remaining337 target groups; fresh SRS without replacement; relative numeric fidelity'
    save(out/'spec.json',spec)
    old_jobs={j['name']:j for j in read(root/'safeauto_jobs.json')}
    jobs=[];mapping=[]
    for i,key in enumerate([catalog['reference']]+portfolio):
        original='safeauto_b0_'+key;job=copy.deepcopy(old_jobs[original]);name='native' if i==0 else 'candidate_'+str(i)
        command=[]
        for x in job['command']:
            if x==str(root/original):x=str(out/name)
            if x==str(root/'safeauto_spec.json'):x=str(out/'spec.json')
            command.append(x)
        job.update(name=name,command=command,timeout_s=2400,needs=[] if i==0 else ['native'])
        jobs.append(job);mapping.append(dict(name=name,key=key,options=lookup[key]['options']))
    code={str(p):sha(p) for p in (root/'source_safeauto/scripts/streaming').glob('*.py')}
    frozen=dict(population=pool,sampled_groups=[r['group'] for r in samples],n=299,seed=seed,
        excluded_groups=sorted(excluded),candidates=mapping,K=len(portfolio),family_beta=.05,
        event='first two tokens/pixels/RNG differ or Speed/Course missing or abs difference >0.5 in either repeat',
        old_freeze_sha256=sha(ROOT/'runs/streaming/safeauto_certificate_20261103/frozen.json'),
        selected_search_sha256=sha(root/'agents/safeauto_guided_0/result.json'),code_sha256=code,
        weights=old['weights'],spec_sha256=sha(out/'spec.json'),jobs=jobs,
        bridge_sha256=sha(root/'bnb_stream_bridge.so'),frozen_epoch=time.time())
    save(out/'frozen.json',frozen)
    return frozen


def analyze(out):
    frozen=read(out/'frozen.json');end=read(out/'supervisor/finished.json')
    if not end['all_ok']:
        result=dict(status='incomplete',processes=end);save(out/'certificate.json',result);return result
    base=measured('safeauto',out/'native');ids=read(out/'spec.json')['sample_ids']
    assert len(base)==2*frozen['n']
    expected={(str(sid),repeat) for sid in ids for repeat in (0,1)}
    assert {(str(r['sample_id']),r['repeat']) for r in base}==expected
    results=[]
    for candidate in frozen['candidates'][1:]:
        rows=measured('safeauto',out/candidate['name']);assert len(rows)==len(base)
        result=checks('safeauto',rows,base);by_id={}
        for row in result['checks']:by_id.setdefault(row['request'][1],[]).append(row)
        failures=sum(not all(r['bounded'] for r in records) for records in by_id.values())
        exact_failures=sum(not all(r['exact'] for r in records) for records in by_id.values())
        upper=upper_count(len(frozen['population']),frozen['n'],failures,.05/frozen['K'])
        indexed={(str(r['sample_id']),r['repeat']):r for r in rows}
        fields=('answers','tokens','pixels','rng_before','rng_after')
        reproducible=all(all(indexed[str(sid),0][f]==indexed[str(sid),1][f] for f in fields) for sid in ids)
        native_index={(str(r['sample_id']),r['repeat']):r for r in base}
        reproducible &= all(all(native_index[str(sid),0][f]==native_index[str(sid),1][f] for f in fields) for sid in ids)
        reason_groups=dict(first_two_answers=set(),numeric_control=set(),pixels_or_rng=set())
        for detail in result['checks']:
            repeat,sid=detail['request'];row=indexed[str(sid),repeat];ref=native_index[str(sid),repeat]
            if row['tokens'][:2]!=ref['tokens'][:2]:reason_groups['first_two_answers'].add(sid)
            if detail['delta'] is None or detail['delta']>.5:reason_groups['numeric_control'].add(sid)
            if any(row[f]!=ref[f] for f in ('pixels','rng_before','rng_after')):reason_groups['pixels_or_rng'].add(sid)
        results.append(dict(**candidate,failures=failures,strict_failures=exact_failures,upper_count=upper,
            upper_risk=upper/len(frozen['population']),mean_ms=mean(r['wall_ms'] for r in rows),
            reproducible=reproducible,checks=result['checks'],
            failure_categories={k:len(v) for k,v in reason_groups.items()},
            max_numeric_delta=max((r['delta'] for r in result['checks'] if r['delta'] is not None),default=None)))
    native_ms=mean(r['wall_ms'] for r in base);curve=[]
    for alpha in (.01,.025,.05):
        allowed=[dict(name='native',mean_ms=native_ms)]+[r for r in results if r['upper_risk']<=alpha and r['reproducible']]
        selected=min(allowed,key=lambda r:r['mean_ms'])
        curve.append(dict(alpha=alpha,selected=selected['name'],mean_ms=selected['mean_ms'],speedup=native_ms/selected['mean_ms']))
    result=dict(status='complete',population=len(frozen['population']),n=frozen['n'],K=frozen['K'],
        native_ms=native_ms,candidates=results,budget_curve=curve,
        process_s=sum(r['wall_s'] for r in end['records']),freeze_sha256=sha(out/'frozen.json'))
    save(out/'certificate.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();root=a.run.resolve()
    deadline=read(root/'safeauto_supervisor/progress.json')[0]['started_epoch']+18*3600
    out=root/'numeric_certificate'
    while not (root/'agents/safeauto_guided_0/result.json').exists():
        if time.time()>deadline:raise RuntimeError('campaign deadline')
        time.sleep(5)
    frozen=prepare(root,out)
    if frozen is None:return
    while not (root/'confirmation_complete.json').exists():
        save(out/'waiting.json',dict(waiting_for='GPU confirmations',heartbeat=time.time()))
        if time.time()>deadline:raise RuntimeError('campaign deadline')
        time.sleep(5)
    # A timeout requires root inspection; never start behind a potentially orphaned GPU job.
    end=read(root/'confirmation_supervisor/finished.json')
    if any(r['status']=='timeout' for r in end['records']):raise RuntimeError('prior GPU timeout requires cleanup')
    for path,h in frozen['code_sha256'].items():assert sha(Path(path))==h
    spec=read(out/'spec.json');assert sha(out/'spec.json')==frozen['spec_sha256']
    assert sha(root/'bnb_stream_bridge.so')==frozen['bridge_sha256']
    assert sha(Path(spec['conversation']))==spec['conversation_sha256']
    for name,info in frozen['weights'].items():assert sha(Path(spec['model_path'])/name)==info['sha256']
    for video,info in spec['video_files'].items():assert sha(Path(spec['upstream'])/video)==info['sha256']
    run(frozen['jobs'],out/'supervisor',min(7200,max(.001,deadline-time.time())))
    result=analyze(out);save(out/'complete.json',dict(status=result['status'],epoch=time.time()))


if __name__=='__main__':main()
