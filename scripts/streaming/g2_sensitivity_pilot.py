"""Controlled raw-domain single-layer interventions; prepare is CPU-only."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import time
from g0_full_space import domains, native_start, bind, identity
from g1_delivery_pilot import check_idle, PYTHON
from safeauto_mixed_census import read, sha, ledger
from analyze_interaction_matrix import checks
from toolbox_supervisor import save

ROOT=Path(__file__).resolve().parents[2]
CONTRACT='pixels/RNG identical; Q1/Q2 tokens identical; parseable Speed/Course max delta <=0.5'


def candidates():
    native=native_start()
    parent=dict(family='layerwise',parameters={k:v[0] for k,v in domains()['layerwise'].items()})
    parent['parameters'].update(feature=1,prefix=1,scales=1,decode='graph')
    children=[]
    for layer in range(32):
        for precision in ('nf4','fp4'):
            child=copy.deepcopy(parent);child['parameters'][f'L{layer}']=precision
            children.append(dict(name=f'layer_{layer:02}_{precision}',candidate=child,
                                 parent_id='parent',parent_candidate_key=identity(parent),layer=layer,precision=precision,role='intervention'))
    random.Random(2026111302).shuffle(children)
    result=[dict(name='native',candidate=native,role='native'),
            dict(name='parent',candidate=parent,role='parent')]
    for index,child in enumerate(children,1):
        result.append(child)
        if index%16==0:
            result.append(dict(name=f'parent_after_{index}',candidate=copy.deepcopy(parent),role='parent_refresh'))
    return result


def make_observation(job, records, repeated, native, parent, cost_s, context):
    native_check=checks('safeauto',records,native)
    events=sorted({str(c['request'][1]) for c in native_check['checks'] if not c['bounded']})
    row=dict(observation_id=job['name'],candidate=job['candidate'],status='complete',
        qualified=not events,loss=statistics.mean(r['wall_ms'] for r in records),cost_s=cost_s,
        event_sample_ids=events,context=context,native_check=native_check,self_replay=repeated,
        strict_event_sample_ids=sorted({str(c['request'][1]) for c in native_check['checks'] if not c['exact']}),
        generated_tokens=[dict(sample_id=str(r['sample_id']),repeat=r['repeat'],
                               per_question=list(map(len,r['tokens']))) for r in records])
    if parent is not None:row['parent_check']=checks('safeauto',records,parent)
    for key in ('parent_id','parent_candidate_key','layer','precision'):
        if key in job:row[key]=job[key]
    # These separate causes are useful for acquisition; they do not replace the common gate.
    refs={(str(r['sample_id']),r['repeat']):r for r in native}
    row['question_token_events']={str(q+1):sorted({str(r['sample_id']) for r in records
        if r['tokens'][q]!=refs[str(r['sample_id']),r['repeat']]['tokens'][q]}) for q in range(3)}
    return row


def validate_receipts(directory, job, records):
    if any(r['graph_captures'] for r in records):raise ValueError('measured capture')
    if job['role']=='native':return
    delivery=read(directory/'delivery_identity.json')
    if delivery['profile_hooks'] or not delivery['warm_all']:raise ValueError('unexpected profiling/cold mode')
    graph=read(directory/'static_decode.json')
    if graph['decode']<=0 or graph['fallbacks'] or graph['captures']!=1:raise ValueError('Graph not actually executing')
    scale=read(directory/'quant_scale_precompute.json')
    expected=7 if job['role']=='intervention' else 0
    if len(scale['modules'])!=expected or scale['expected_quantized_modules']!=expected:
        raise ValueError('scale inventory')
    layers=read(directory/'layer_precision.json')
    choices=[job['candidate']['parameters'][f'L{i}'] for i in range(32)]
    if delivery['layer_choices']!=choices or layers['layer_choices']!=choices:raise ValueError('precision identity')


def prepare(out):
    began=time.monotonic();out.mkdir(parents=True,exist_ok=False);(out/'source').mkdir()
    for p in (ROOT/'scripts/streaming').glob('*.py'):shutil.copy2(p,out/'source'/p.name)
    proposal_path=ROOT/'findings/streaming/g0_data_20261113/sensitivity_development_proposal.json'
    proposal=read(proposal_path);entries=proposal['entries']
    if len(entries)!=32 or len({x['group'] for x in entries})!=32:raise ValueError('expected32distinctgroups')
    prior=ROOT/'runs/streaming/safeauto_mixed_census_20261112_v2_final'
    spec=read(prior/'spec.json');spec['sample_ids']=[str(x['id']) for x in entries]
    spec['source']='G2 32 previously observed development groups; conditional precision interventions'
    conversation=read(spec['conversation']);index={str(row['id']):row for row in conversation}
    videos={}
    for entry in entries:
        if index[str(entry['id'])]['video']!=entry['videos']:raise ValueError('RAG video identity mismatch')
        for relative in entry['videos']:
            p=Path(spec['upstream'])/relative
            videos[relative]=dict(bytes=p.stat().st_size,sha256=sha(p))
    spec['video_files']=videos
    if sha(spec['conversation'])!=spec['conversation_sha256']:raise ValueError('conversation changed')
    save(out/'spec.json',spec);save(out/'development_targets.json',entries)
    artifact=ROOT/'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so'
    jobs=[]
    for job in candidates():
        binding=bind(job['candidate'],spec=out/'spec.json',out=out/job['name'],python=PYTHON,
                     source_dir=out/'source',artifacts=dict(bnb_stream_bridge=artifact))
        if binding['status']!='bound_cpu':raise ValueError(binding)
        for filename,value in binding['json_files'].items():save(Path(filename),value)
        jobs.append(dict(job,binding=binding,command=binding['command'],timeout_s=600))
    save(out/'jobs.json',jobs)
    g1=ROOT/'runs/streaming/g1_delivery_20261113_v2'
    if read(g1/'finished.json')['completed']!=24:raise ValueError('G1 incomplete')
    g1identity=read(g1/'frozen.json')['identity_reuse']
    # Recheck model/tower metadata against the newly completed delivery run.
    old=read(prior/'frozen.json'); model_stats={}
    for path,digest in g1identity['lm_hashes_rechecked'].items():
        p=Path(path);s=p.stat()
        if sha(path)!=digest:raise ValueError('LM weight identity changed')
        model_stats[path]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,resolved=str(p.resolve()),sha256=digest)
    for path,info in old['pending_files'].items():
        if info.get('kind')=='vision_tower':
            p=Path(path);s=p.stat()
            if s.st_size!=info['bytes'] or s.st_mtime_ns!=info['mtime_ns'] or str(p.resolve())!=info['resolved_path']:
                raise ValueError('vision identity changed')
            model_stats[path]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,resolved=str(p.resolve()))
    frozen=dict(protocol='G2 single-layer conditional sensitivity v1',status='prepared_pending_review',
        budget_s=18000,timeout_s=600,prepared_epoch=time.time(),sample_ids=spec['sample_ids'],
        input_role='previously observed development, not certification',contract=CONTRACT,
        objective='controlled sensitivity and delivery costs conditional on fixed outer; G3 retains full raw domain',
        proposal_sha256=sha(proposal_path),g1_freeze_sha256=sha(g1/'frozen.json'),model_stats=model_stats,
        source_sha256={str(p):sha(p) for p in (out/'source').glob('*.py')},
        inputs_sha256={str(p):sha(p) for p in list(out.glob('*choices.json'))+[out/'spec.json',out/'jobs.json',out/'development_targets.json',artifact]},
        video_sha256={str(Path(spec['upstream'])/p):info['sha256'] for p,info in videos.items()},
        conversation_sha256={spec['conversation']:spec['conversation_sha256']},
        upstream_python_sha256=old['upstream_python_sha256'],preparation_cost_s=time.monotonic()-began)
    save(out/'frozen.json',frozen)


def correct_parent_drift(observations):
    parents=sorted([o for o in observations if o.get('role') in ('parent','parent_refresh')
                    and o['status']=='complete' and o['qualified']],key=lambda o:o['measurement_midpoint_epoch'])
    corrected=[]
    for child in observations:
        if child.get('role')!='intervention' or child['status']!='complete':continue
        t=child['measurement_midpoint_epoch']
        before=[p for p in parents if p['measurement_midpoint_epoch']<=t]
        after=[p for p in parents if p['measurement_midpoint_epoch']>=t]
        if before and after:
            left,right=before[-1],after[0]
            gap=right['measurement_midpoint_epoch']-left['measurement_midpoint_epoch']
            weight=(t-left['measurement_midpoint_epoch'])/gap if gap else 0
            reference=left['loss']*(1-weight)+right['loss']*weight
            method='linear_interpolation';ids=[left['observation_id'],right['observation_id']]
        elif parents:
            nearest=min(parents,key=lambda p:abs(t-p['measurement_midpoint_epoch']))
            reference=nearest['loss'];method='nearest_parent';ids=[nearest['observation_id']]
        else:continue
        corrected.append(dict(observation_id=child['observation_id'],layer=child['layer'],precision=child['precision'],
            measured_ms=child['loss'],parent_ms=reference,delta_ms=child['loss']-reference,
            method=method,parent_observations=ids,qualified=child['qualified']))
    return corrected


def run(out):
    start=time.monotonic();frozen=read(out/'frozen.json');progress=[];observations=[];native=parent=None
    status='stopped';reason=None;process=None;deadline=start+frozen['budget_s']-frozen['preparation_cost_s']
    context=dict(source_identity=sha(out/'frozen.json'),sample_ids=frozen['sample_ids'],contract=CONTRACT,
                 task='SafeAuto three-question fixed-RAG development intervention',input_role=frozen['input_role'])
    try:
        authorization=read(out/'authorization.json')
        if authorization.get('freeze_sha256')!=sha(out/'frozen.json') or authorization.get('approved') is not True:
            raise ValueError('review authorization does not match frozen package')
        for path,digest in {**frozen['source_sha256'],**frozen['inputs_sha256'],**frozen['video_sha256'],
                            **frozen['conversation_sha256'],**frozen['upstream_python_sha256']}.items():
            if sha(path)!=digest:raise ValueError('identity changed: '+path)
        for path,info in frozen['model_stats'].items():
            p=Path(path);s=p.stat()
            if s.st_size!=info['bytes'] or s.st_mtime_ns!=info['mtime_ns'] or str(p.resolve())!=info['resolved']:
                raise ValueError('model identity metadata changed')
        for job in read(out/'jobs.json'):
            if deadline-time.monotonic()<job['timeout_s']+30:raise RuntimeError('insufficient next-job budget reserve')
            if shutil.disk_usage(out).free<25*2**30:raise RuntimeError('disk reserve')
            check_idle();began=time.monotonic();process=None
            charged=dict(name=job['name'],started_epoch=time.time());observation=None
            try:
                with (out/(job['name']+'.log')).open('w') as log:
                    process=subprocess.Popen(job['command'],cwd=str(out),stdout=log,stderr=subprocess.STDOUT,
                        env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
                                 TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib'),
                        start_new_session=True)
                    while process.poll() is None:
                        save(out/'active.json',dict(name=job['name'],pid=process.pid,heartbeat_epoch=time.time()))
                        if time.monotonic()-began>job['timeout_s'] or time.monotonic()>deadline:raise RuntimeError('timeout')
                        time.sleep(2)
                if process.returncode:raise RuntimeError(f'worker exit {process.returncode}')
                records,repeated=ledger(out/job['name'],frozen['sample_ids'])
                validate_receipts(out/job['name'],job,records)
                if job['role']=='native':
                    if not all(repeated.values()):raise ValueError('native self replay failed')
                    native=records
                observation=make_observation(job,records,repeated,native,parent,0,context)
                parent_refs=[o['observation_id'] for o in observations if o.get('role') in ('parent','parent_refresh')]
                observation['additional_parent_refs']=parent_refs[1:]
                observation['paired_parent_observation_id']=parent_refs[-1] if parent_refs else None
                if job['role'] in ('parent','parent_refresh'):
                    if not observation['qualified']:raise ValueError('parent failed native quality gate')
                    parent=records
                charged['status']='ok'
            except Exception as error:
                charged.update(status='failed',reason=repr(error));raise
            finally:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                cost=time.monotonic()-began;charged['wall_s']=cost;progress.append(charged)
                if observation is None:
                    observation=dict(observation_id=job['name'],candidate=job['candidate'],status='failed',qualified=False,
                        loss=None,cost_s=cost,event_sample_ids=[],context=context,reason=charged.get('reason'))
                    for key in ('parent_id','parent_candidate_key','layer','precision'):
                        if key in job:observation[key]=job[key]
                observation.update(cost_s=cost,role=job['role'],measurement_midpoint_epoch=charged['started_epoch']+cost/2)
                observations.append(observation)
                save(out/'progress.json',progress);save(out/'observations.json',observations)
                (out/'active.json').unlink(missing_ok=True)
            if job['role']=='parent':
                save(out/'calibration.json',dict(native_s=progress[0]['wall_s'],parent_s=cost,
                    remaining_s=deadline-time.monotonic(),remaining_jobs_parent_costs_s=(70-len(progress))*cost,
                    note='conditional planning estimate, no budget expansion and no unobserved speed guarantee'))
        status='complete'
    except Exception as error:reason=repr(error)
    finally:
        corrected=correct_parent_drift(observations)
        save(out/'parent_corrected_costs.json',corrected)
        elapsed=time.monotonic()-start+frozen['preparation_cost_s']
        summary=dict(status=status,reason=reason,wall_s=elapsed,preparation_cost_s=frozen['preparation_cost_s'],
            process_cost_s=sum(p['wall_s'] for p in progress),completed=sum(p['status']=='ok' for p in progress),
            expected=70,qualified=sum(o['qualified'] for o in observations),observation_count=len(observations))
        summary['shared_control_cost_s']=elapsed-summary['process_cost_s']
        if elapsed>frozen['budget_s']:summary.update(status='stopped',reason='budget exceeded')
        save(out/'finished.json',summary)
        (out/'report.md').write_text('# G2 controlled sensitivity\n\n'+json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();out=args.out.resolve()
    if args.mode=='prepare':prepare(out)
    else:run(out)
