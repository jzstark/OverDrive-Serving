"""Paid outer-control selection followed by conditional precision interventions."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time
from g0_full_space import bind, domains, identity
from g1_delivery_pilot import check_idle, PYTHON
from g2_sensitivity_pilot import CONTRACT, make_observation, correct_parent_drift
from safeauto_mixed_census import read, sha, ledger
from toolbox_supervisor import save

ROOT=Path(__file__).resolve().parents[2]


def cleanup_group(process):
    """Terminate descendants even after their session leader exited."""
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:process.wait(timeout=5)
    except subprocess.TimeoutExpired:pass
    try:os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    process.wait()


def controls():
    result=[]
    for feature in (0,1):
        for prefix in (0,1):
            for execution in (None,'graph'):
                parameters={k:v[0] for k,v in domains()['layerwise'].items()}
                parameters.update(feature=feature,prefix=prefix,decode=execution,scales=1)
                result.append(dict(name=f'control_f{feature}_p{prefix}_{execution or "eager"}',
                    candidate=dict(family='layerwise',parameters=parameters),role='control'))
    return result


def select_control(observations):
    order={j['name']:i for i,j in enumerate(controls())}
    good=[o for o in observations if o.get('control_name') in order and o['status']=='complete' and o['qualified']]
    if not good:raise ValueError('no qualified outer control')
    return min(good,key=lambda o:(o['loss'],order[o['control_name']]))


def children(parent):
    result=[]
    for layer in range(32):
        for precision in ('nf4','fp4'):
            c=copy.deepcopy(parent);c['parameters'][f'L{layer}']=precision
            result.append(dict(name=f'layer_{layer:02}_{precision}',candidate=c,role='intervention',
                parent_id='parent',parent_candidate_key=identity(parent),layer=layer,precision=precision))
    random.Random(2026111302).shuffle(result)
    jobs=[]
    for i,job in enumerate(result,1):
        jobs.append(job)
        if i%16==0:jobs.append(dict(name=f'parent_after_{i}',candidate=copy.deepcopy(parent),role='parent_refresh'))
    return jobs


def receipt(directory, job, records):
    if any(r['graph_captures'] for r in records):raise ValueError('measured capture')
    d=read(directory/'delivery_identity.json');values=job['candidate']['parameters']
    choices=[values[f'L{i}'] for i in range(32)]
    if d['profile_hooks'] or not d['warm_all'] or d['layer_choices']!=choices:raise ValueError('delivery identity')
    if d['execution']!=(values['decode'] or 'eager') or d['valid_length']:raise ValueError('decode identity')
    scale=read(directory/'quant_scale_precompute.json');expected=7*sum(q!='fp16' for q in choices)
    if len(scale['modules'])!=expected or scale['expected_quantized_modules']!=expected:raise ValueError('scale inventory')
    if values['decode']=='graph':
        graph=read(directory/'static_decode.json')
        if graph['decode']<=0 or graph['fallbacks'] or graph['captures']!=1:raise ValueError('Graph fallback/missing execution')
    layers=read(directory/'layer_precision.json')
    if layers['layer_choices']!=choices:raise ValueError('precision identity')


def prepare(out, old, prior_preparation=None):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=False);(out/'controller').mkdir()
    # Workers remain byte-for-byte the v2 snapshot; only the new controller is separate.
    for p in (old/'source').glob('*.py'):shutil.copy2(p,out/'controller'/p.name)
    shutil.copy2(Path(__file__),out/'controller'/Path(__file__).name)
    oldf=read(old/'frozen.json');oldend=read(old/'finished.json')
    if oldend['reason']!="ValueError('parent failed native quality gate')":raise ValueError('unexpected predecessor')
    for path,digest in {**oldf['source_sha256'],**oldf['inputs_sha256'],**oldf['video_sha256'],
                        **oldf['conversation_sha256'],**oldf['upstream_python_sha256']}.items():
        if sha(path)!=digest:raise ValueError('predecessor identity changed: '+path)
    oldobs=read(old/'observations.json')
    if len(oldobs)!=2 or not oldobs[0]['qualified'] or oldobs[1]['qualified']:raise ValueError('wrong imported gates')
    imported=copy.deepcopy(oldobs)
    for obs,control_name in zip(imported,('control_f0_p0_eager','control_f1_p1_graph')):
        obs['origin_observation_id']=obs['observation_id'];obs['origin_directory']=str(old)
        obs['control_name']=control_name;obs['role']='control'
        if obs['observation_id']=='parent':obs['observation_id']=control_name
    imported[0]['construction_note']='Actual legacy native, scale off; 00/eager control reuses its result. FP16 scale no-op/layerwise construction is separately materialized if selected.'
    save(out/'imported_observations.json',imported)
    frozen=dict(protocol='G2 v3 paid 8-outer selection then single-layer sensitivity',budget_s=18000,
        predecessor=str(old),predecessor_freeze_sha256=sha(old/'frozen.json'),
        predecessor_result_sha256=sha(old/'finished.json'),predecessor_cost_s=oldend['wall_s'],
        predecessor_observation_sha256=sha(old/'observations.json'),
        source_identity=oldobs[0]['context']['source_identity'],sample_ids=oldf['sample_ids'],
        spec=str(old/'spec.json'),worker_source_dir=str(old/'source'),
        artifact=str(ROOT/'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so'),
        controller_sha256={str(p):sha(p) for p in (out/'controller').glob('*.py')},
        imported_observation_sha256=sha(out/'imported_observations.json'),
        controls=controls(),seed=2026111302,preparation_cost_s=time.monotonic()-start,
        selection='minimum observed complete-request mean among qualified controls; ties follow declared f,p,execution order',
        stop='native identity/replay; selected materialized parent gate; refreshed parent gate; infrastructure; budget',
        actual_processes_total=77,new_processes=75,status='prepared_pending_review')
    if prior_preparation is not None:
        prior=read(prior_preparation)
        frozen['current_preparation_cost_s']=frozen['preparation_cost_s']
        frozen['superseded_preparation']=dict(path=str(prior_preparation),sha256=sha(prior_preparation),
            cost_s=prior['preparation_cost_s'],executed=False)
        frozen['preparation_cost_s']+=prior['preparation_cost_s']
    save(out/'frozen.json',frozen)


def run(out):
    start=time.monotonic();f=read(out/'frozen.json');old=Path(f['predecessor']);oldf=read(old/'frozen.json')
    spent=f['predecessor_cost_s']+f['preparation_cost_s'];deadline=start+f['budget_s']-spent
    progress=[];observations=read(out/'imported_observations.json');status='stopped';reason=None
    native,native_repeat=ledger(old/'native',f['sample_ids']);parent=None
    context=observations[0]['context']
    save(out/'observations.json',observations)

    def execute(job):
        nonlocal parent
        if deadline-time.monotonic()<630:raise RuntimeError('insufficient next-job budget reserve')
        if shutil.disk_usage(out).free<25*2**30:raise RuntimeError('disk reserve')
        check_idle();began=time.monotonic();process=None;observation=None
        row=dict(name=job['name'],started_epoch=time.time())
        try:
            binding=bind(job['candidate'],spec=f['spec'],out=out/job['name'],python=PYTHON,
                source_dir=f['worker_source_dir'],artifacts=dict(bnb_stream_bridge=Path(f['artifact'])))
            if binding['status']!='bound_cpu':raise ValueError(binding)
            for path,value in binding['json_files'].items():save(Path(path),value)
            save(out/(job['name']+'_binding.json'),binding)
            with (out/(job['name']+'.log')).open('w') as log:
                process=subprocess.Popen(binding['command'],cwd=str(out),stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
                    TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib'),
                    start_new_session=True)
                while process.poll() is None:
                    save(out/'active.json',dict(name=job['name'],pid=process.pid,heartbeat_epoch=time.time()))
                    if time.monotonic()-began>600 or time.monotonic()>deadline:raise RuntimeError('timeout')
                    time.sleep(2)
            if process.returncode:raise RuntimeError(f'worker exit {process.returncode}')
            records,repeated=ledger(out/job['name'],f['sample_ids']);receipt(out/job['name'],job,records)
            observation=make_observation(job,records,repeated,native,parent,0,context)
            refs=[o['observation_id'] for o in observations if o.get('role') in ('parent','parent_refresh')]
            observation['paired_parent_observation_id']=refs[-1] if refs else None
            observation['additional_parent_refs']=refs[1:]
            if job['role']=='control':observation['control_name']=job['name']
            if job['role'] in ('parent','parent_refresh'):
                if not observation['qualified']:raise ValueError('selected/refreshed parent failed native quality gate')
                parent=records
            row['status']='ok'
        except Exception as error:row.update(status='failed',reason=repr(error));raise
        finally:
            if process is not None:
                cleanup_group(process)
            cost=time.monotonic()-began;row['wall_s']=cost;progress.append(row)
            if observation is None:
                observation=dict(observation_id=job['name'],candidate=job['candidate'],status='failed',qualified=False,
                    loss=None,cost_s=cost,event_sample_ids=[],context=context,reason=row.get('reason'))
                for key in ('parent_id','parent_candidate_key','layer','precision'):
                    if key in job:observation[key]=job[key]
            observation.update(cost_s=cost,role=job['role'],measurement_midpoint_epoch=row['started_epoch']+cost/2)
            observations.append(observation);save(out/'observations.json',observations);save(out/'progress.json',progress)
            (out/'active.json').unlink(missing_ok=True)
        return observation

    try:
        authorization=read(out/'authorization.json')
        if authorization.get('approved') is not True or authorization.get('freeze_sha256')!=sha(out/'frozen.json'):
            raise ValueError('authorization mismatch')
        if not all(native_repeat.values()):raise ValueError('native self replay')
        if sha(old/'frozen.json')!=f['predecessor_freeze_sha256'] or sha(old/'finished.json')!=f['predecessor_result_sha256']:
            raise ValueError('predecessor changed')
        if sha(old/'observations.json')!=f['predecessor_observation_sha256'] or sha(out/'imported_observations.json')!=f['imported_observation_sha256']:
            raise ValueError('imported observations changed')
        for path,digest in {**f['controller_sha256'],**oldf['source_sha256'],**oldf['inputs_sha256'],**oldf['video_sha256'],
                            **oldf['conversation_sha256'],**oldf['upstream_python_sha256']}.items():
            if sha(path)!=digest:raise ValueError('identity changed: '+path)
        for path,info in oldf['model_stats'].items():
            p=Path(path);st=p.stat()
            if st.st_size!=info['bytes'] or st.st_mtime_ns!=info['mtime_ns'] or str(p.resolve())!=info['resolved']:
                raise ValueError('model metadata changed')
        reused={o['control_name'] for o in observations}
        for job in f['controls']:
            if job['name'] not in reused:execute(job)
        selected=select_control(observations)
        parent_candidate=next(j['candidate'] for j in f['controls'] if j['name']==selected['control_name'])
        save(out/'selection.json',dict(selected_observation_id=selected['observation_id'],
            control_name=selected['control_name'],candidate=parent_candidate,loss=selected['loss'],
            selected_parent_id='parent',parent_confirmation_status='pending',
            control_observations=[o['observation_id'] for o in observations]))
        confirmation=execute(dict(name='parent',candidate=parent_candidate,role='parent'))
        selection=read(out/'selection.json');selection['parent_confirmation_status']='qualified';save(out/'selection.json',selection)
        future=children(parent_candidate);save(out/'intervention_jobs.json',future)
        remaining=deadline-time.monotonic();estimated=len(future)*confirmation['cost_s']
        save(out/'calibration.json',dict(remaining_s=remaining,parent_process_s=confirmation['cost_s'],
            remaining_jobs=len(future),projected_remaining_s=estimated))
        if estimated>remaining:raise RuntimeError('calibrated remaining jobs exceed fixed remaining budget')
        for job in future:execute(job)
        status='complete'
    except Exception as error:reason=repr(error)
    finally:
        try:save(out/'parent_corrected_costs.json',correct_parent_drift(observations))
        except Exception as error:status='stopped';reason='analysis: '+repr(error)
        elapsed=spent+time.monotonic()-start
        result=dict(status=status,reason=reason,wall_s=elapsed,predecessor_cost_s=f['predecessor_cost_s'],
            preparation_cost_s=f['preparation_cost_s'],new_process_cost_s=sum(p['wall_s'] for p in progress),
            new_completed=sum(p['status']=='ok' for p in progress),expected_new=75,actual_processes_including_prior=len(progress)+2,
            observation_count=len(observations),qualified=sum(o['qualified'] for o in observations))
        result['process_cost_s']=sum(o['cost_s'] for o in observations)
        result['shared_control_cost_s']=elapsed-result['process_cost_s']
        result['selected_parent_id']='parent' if any(o['observation_id']=='parent' and o['qualified'] for o in observations) else None
        if elapsed>f['budget_s']:result.update(status='stopped',reason='budget exceeded')
        save(out/'finished.json',result)
        (out/'report.md').write_text('# G2 v3 outer selection and sensitivity\n\n'+json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('--out',type=Path,required=True);p.add_argument('--predecessor',type=Path);p.add_argument('--prior-preparation',type=Path)
    args=p.parse_args()
    if args.mode=='prepare':
        if args.predecessor is None:p.error('--predecessor required for prepare')
        prepare(args.out.resolve(),args.predecessor.resolve(),args.prior_preparation.resolve() if args.prior_preparation else None)
    else:run(args.out.resolve())
