"""Frozen six-case Impromptu raw-input pilot; prepare never starts a GPU."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from h3_impromptu_domain import engine_start,identity,native_failure,native_start
from g3_resume_search import read,save,sha
from h_followup_supervisor import process_identity
from h1_followup_campaign import attempt_wall
from analyze_decode_tools import trajectory,error

ROOT=Path(__file__).resolve().parents[2]
HF='/home/stark/Tools/anaconda3/envs/impromptu/bin/python'
VLLM='/home/stark/Tools/anaconda3/envs/impromptu-vllm/bin/python'


def cases():
    native=engine_start();invalid=deepcopy(native);alias=deepcopy(native)
    invalid['parameters'].update(lookup_min=8,lookup_max=2)
    alias['parameters'].update(spec_tokens=3,lookup_min=1,lookup_max=8)
    template=deepcopy(native);template['parameters'].update(template=True,precision='fp8')
    ngram=deepcopy(native);ngram['parameters'].update(mode='ngram',spec_tokens=16)
    return [dict(name=name,candidate=candidate) for name,candidate in (
        ('hf_native',native_start()),('vllm_native',native),('invalid_lookup',invalid),
        ('native_alias',alias),('template_fp8',template),('ngram',ngram))]


def choose_inputs(inputs,frames,count=6):
    meta=read(inputs/'manifest.json');by_source={r['source_row_index']:r for r in meta['frames']}
    selected=[];seen=set()
    for frame in read(frames)['frames']:
        source=frame['extras']['source_row_index'];row=by_source[source]
        record=read(inputs/f"frame_{row['frame_id']}.json")
        path=Path(record['source_image'])
        physical=(str(path.resolve()),record['source_image_sha256'])
        if physical in seen:continue
        if sha(path)!=record['source_image_sha256']:raise ValueError('raw input identity changed')
        if (record['scene_id'],record['sample_id'])!=(row['scene_id'],row['sample_id']):
            raise ValueError('scene/sample identity mismatch')
        seen.add(physical);selected.append(record)
        if len(selected)==count:break
    if len(selected)!=count:raise ValueError('not enough unique available exposed inputs')
    return selected


def measured(out,spec):
    rows=[r for r in read(out/'records.json') if r['repeat']>=0]
    expected={(i,r) for i in range(len(spec['records'])) for r in (0,1)}
    keys=[(r['index'],r['repeat']) for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=expected or read(out/'complete.json')['measured']!=len(expected):
        raise ValueError('incomplete/duplicate measured ledger')
    for row in rows:
        source=spec['records'][row['index']]
        if (row['sample_id'],row['scene_id'],row['image_png_sha256'])!=(source['sample_id'],source['scene_id'],source['image_png_sha256']):
            raise ValueError('input identity changed in measured ledger')
        expected_ids=__import__('hashlib').sha256(json.dumps(source['input_ids']).encode()).hexdigest()
        if row['input_ids_sha256']!=expected_ids:raise ValueError('canonical token identity changed')
        total=sum(row[k] for k in ('preparation_ms','engine_ms','publication_ms'))
        if abs(total-row['wall_ms'])>1e-5:raise ValueError('timing components do not sum to raw-to-publish')
    return rows


def assess(rows,reference):
    by={(r['index'],r['repeat']):r for r in reference}
    if {(r['index'],r['repeat']) for r in rows}!=set(by):raise ValueError('quality targets differ')
    details=[]
    for row in rows:
        ref=by[row['index'],row['repeat']]
        delta=error(trajectory(row['text']),trajectory(ref['text']))
        details.append(dict(index=row['index'],sample_id=row['sample_id'],repeat=row['repeat'],
                            exact=row['tokens']==ref['tokens'],trajectory_mean_l2_m=delta,
                            event=delta is None or delta>.5))
    events=sorted({d['sample_id'] for d in details if d['event']})
    paired={r['index']:r for r in rows if r['repeat']==0}
    self_exact=all(row['tokens']==paired[row['index']]['tokens'] for row in rows if row['repeat']==1)
    return dict(qualified=not events,event_sample_ids=events,details=details,self_exact=self_exact,
        exact=all(d['exact'] for d in details),loss_ms=sum(r['wall_ms'] for r in rows)/len(rows),
        stage_means_ms={k:sum(r[k] for r in rows)/len(rows) for k in ('preparation_ms','engine_ms','publication_ms')})


def file_identity(path,hash_now=True,expected=None):
    path=Path(path);stat=path.stat()
    return dict(path=str(path),resolved=str(path.resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
                sha256=sha(path) if hash_now else expected,verified_now=hash_now)


def package_versions(python):
    command="""import importlib.metadata,json
result={}
for name in ('torch','transformers','vllm','llamafactory','Pillow'):
    try:result[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:pass
print(json.dumps(result))
"""
    return json.loads(subprocess.check_output([python,'-c',command],text=True,timeout=60))


def prepare(out,protocol,prior_preparation=None,cpu_validation=None):
    started=time.monotonic();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    source=out/'source';scripts=source/'scripts/streaming';scripts.mkdir(parents=True)
    for path in Path(__file__).resolve().parent.glob('*.py'):shutil.copy2(path,scripts/path.name)
    adapter=source/'adapters/impromptu';adapter.mkdir(parents=True)
    for name in ('__init__.py','golden.py'):shutil.copy2(ROOT/'adapters/impromptu'/name,adapter/name)
    cfg=read(ROOT/'runs/streaming/interaction_20261103/impromptu_fresh_runtime/optimized.json')
    inputs=Path(cfg['inputs_dir']);records=choose_inputs(inputs,Path(cfg['frames_path']))
    template=out/'template.json';shutil.copy2(cfg['template'],template)
    meta=read(inputs/'manifest.json')
    spec=dict(records=records,processor=meta['processor_path'],model=cfg['model_view'],hf_python=HF,
        template=str(template),input_contract=meta['contract'],exposure='already exposed development; no independent certification',
        input_selection='first six distinct physical JPEGs in frozen prior33-frame order, without output reads')
    save(out/'spec.json',spec);shutil.copy2(protocol,out/'protocol.md')
    identity_source=ROOT/'runs/streaming/interaction_20261103/impromptu_expanded/vllm/identity.json'
    previous_weights=read(identity_source)['weights'];inventory=[]
    for directory in (Path(spec['model']),Path(spec['processor'])):
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix in ('.json','.txt','.model','.py'):
                inventory.append(file_identity(path))
    for name,digest in previous_weights.items():inventory.append(file_identity(Path(spec['model'])/name,False,digest))
    # Freeze the upstream canonicalizer implementation, not merely this adapter.
    lf=Path(subprocess.check_output([HF,'-c',"import importlib.util;print(importlib.util.find_spec('llamafactory').origin)"],text=True,timeout=30).strip()).parent
    upstream_python={str(p):sha(p) for p in lf.rglob('*.py')}
    packages={}
    for name,python in [('hf',HF),('vllm',VLLM)]:
        packages[name]=package_versions(python)
    save(out/'inventory.json',dict(model_processor=inventory,upstream_python_sha256=upstream_python,
        weights_sha_origin=str(identity_source),weights_full_hash_check='pending GPU-idle pilot preflight',packages=packages))
    jobs=[]
    for job in cases():
        candidate=out/(job['name']+'_candidate.json');save(candidate,job['candidate'])
        python=HF if job['candidate']['family']=='hf_native' else VLLM
        jobs.append(dict(job,argv=[python,str(scripts/'h3_impromptu_worker.py'),'--spec',str(out/'spec.json'),
                        '--candidate',str(candidate),'--out',str(out/job['name'])],timeout_s=600))
    save(out/'jobs.json',jobs)
    runtime=ROOT/'runs/streaming/driver_595_71_05_20261114/runtime.json'
    files=list(source.rglob('*.py'))+list(out.glob('*.json'))+[out/'protocol.md',identity_source,runtime]
    files += [inputs/'manifest.json',Path(cfg['frames_path']),ROOT/'adapters/impromptu/adapter.py']
    prior_cost=0.;validation_cost=0.;validation_receipts=[]
    if prior_preparation is not None:
        prior_preparation=Path(prior_preparation).resolve()
        if (prior_preparation.parent/'finished.json').exists():raise ValueError('superseded preparation was executed')
        prior_frozen=read(prior_preparation)
        prior_cost=prior_frozen['preparation_s'];files.append(prior_preparation)
        validation_receipts=prior_frozen.get('cpu_validation_receipts',[])
        for receipt in validation_receipts:
            if sha(receipt['path'])!=receipt['sha256']:raise ValueError('carried validation receipt changed')
            files.append(Path(receipt['path']))
    if cpu_validation is not None:
        cpu_validation=Path(cpu_validation).resolve()
        receipt=dict(path=str(cpu_validation),sha256=sha(cpu_validation))
        if any(r['path']==receipt['path'] and r['sha256']==receipt['sha256'] for r in validation_receipts):
            raise ValueError('CPU validation fee already carried')
        validation_cost=read(cpu_validation)['canonicalizer_cpu_smoke']['wall_s']
        if not 0<=validation_cost<3600:raise ValueError('invalid CPU validation fee')
        receipt['cost_s']=validation_cost;validation_receipts.append(receipt);files.append(cpu_validation)
    save(out/'frozen.json',dict(seed=2026111603,source_root=str(source),controller_python=sys.executable,
        budget_s=3600,job_timeout_s=600,reserve_bytes=25*2**30,launch_free_bytes=27*2**30,
        runtime_manifest=str(runtime),source_sha256={str(p):sha(p) for p in files},
        preparation_s=prior_cost+validation_cost+time.monotonic()-started,prior_preparation_s=prior_cost,
        cpu_validation_receipts=validation_receipts,new_cpu_validation_s=validation_cost,
        superseded_preparation=str(prior_preparation) if prior_preparation else None,prepared_epoch=time.time(),
        task='six fixed interface cases, no search or independent qualification'))
    save(out/'task.json',dict(id='h3_impromptu_pilot',root=str(out),terminal=str(out/'finished.json'),
        argv=[sys.executable,str(scripts/'h3_pilot.py'),'run','--out',str(out)],cwd=str(out),
        timeout_s=3600,max_attempts=3,requires=[],source_sha256={str(out/'frozen.json'):sha(out/'frozen.json')}))


def run(out):
    started=time.monotonic();done=threading.Event();workers=[];stage='preflight';thread=None
    f=read(out/'frozen.json');spec=read(out/'spec.json');jobs=read(out/'jobs.json')
    paid=read(out/'paid.json') if (out/'paid.json').exists() else []
    current=os.environ.get('H_SUPERVISOR_ATTEMPT_DIR');attempts=os.environ.get('H_SUPERVISOR_TASK_ATTEMPTS')
    if not current or not attempts:raise ValueError('requires supervisor attempt clocks')
    prior=attempt_wall(attempts,current)
    def cost():return f['preparation_s']+prior+time.monotonic()-started
    def heartbeat():
        while not done.is_set():
            save(out/'state.json',dict(status='running',stage=stage,heartbeat_epoch=time.time(),
                workers=deepcopy(workers),cost_s=cost(),completed_ids=[r['name'] for r in paid]))
            done.wait(3)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    status='blocked';reason=None;process=None
    try:
        auth=read(out/'authorization.json')
        if auth.get('approved') is not True or auth.get('freeze_sha256')!=sha(out/'frozen.json'):raise ValueError('authorization mismatch')
        for path,digest in f['source_sha256'].items():
            if sha(path)!=digest:raise ValueError('frozen source/input changed: '+path)
        if shutil.disk_usage(out).free<f['launch_free_bytes']:
            status='waiting_resources';reason='disk_growth_reserve';return
        from driver_runtime import runtime_environment
        os.environ.update(runtime_environment(f['runtime_manifest']))
        inventory=read(out/'inventory.json')
        for name,python in [('hf',HF),('vllm',VLLM)]:
            if name in inventory.get('packages',{}) and package_versions(python)!=inventory['packages'][name]:
                raise ValueError('worker environment versions changed: '+name)
        for entry in inventory['model_processor']:
            path=Path(entry['path']);stat=path.stat()
            if (stat.st_size,stat.st_mtime_ns,str(path.resolve()))!=(entry['bytes'],entry['mtime_ns'],entry['resolved']):
                raise ValueError('model/processor stat identity changed')
            if sha(path)!=entry['sha256']:raise ValueError('model/processor hash mismatch')
        for path,digest in inventory['upstream_python_sha256'].items():
            if sha(path)!=digest:raise ValueError('upstream canonicalizer source changed')
        for row in spec['records']:
            if sha(row['source_image'])!=row['source_image_sha256']:raise ValueError('raw JPEG changed')
        save(out/'preflight.json',dict(complete=True,epoch=time.time(),model_weights_full_hash=True))
        from g3_full_space_oracle import cleanup_group,wait_for_gpu_idle
        def finish_job(job,row):
            try:
                if row['candidate']!=job['candidate'] or row['name']!=job['name']:
                    raise ValueError('paid case identity differs from frozen job')
                if native_failure(job['candidate']) and row['status']!='native_rejected':
                    row['fatal']='invalid raw lookup did not produce expected native rejection'
                if row['status']=='ok':
                    data=measured(out/job['name'],spec)
                    reference=data if job['name']=='hf_native' else measured(out/'hf_native',spec)
                    row.update(assess(data,reference))
                    if job['name']=='native_alias':
                        alias=assess(data,measured(out/'vllm_native',spec));row['native_alias_exact']=alias['exact']
                        if not alias['exact']:row['fatal']='native inactive-argument output mismatch'
                    if job['name'] in ('hf_native','vllm_native') and not row['self_exact']:
                        row['fatal']='native self-replay mismatch'
                    if job['name']=='hf_native' and not row['qualified']:row['fatal']='native output cannot satisfy existing trajectory parser'
                elif job['name'] in ('hf_native','vllm_native') or row['status']=='infrastructure_failure':
                    row['fatal']='native or infrastructure process failure'
            except Exception as exc:
                row.update(status='infrastructure_failure',fatal=f'ledger/identity check: {type(exc).__name__}: {exc}')
            paid.append(row);save(out/'paid.json',paid);save(out/(job['name']+'_receipt.json'),row)
            (out/'pending.json').unlink(missing_ok=True)
            if row.get('fatal'):raise RuntimeError(row['fatal'])
        # Recover a completed ledger after runner death; never repeat a paid case.
        if (out/'pending.json').exists():
            pending=read(out/'pending.json');job=next(j for j in jobs if j['name']==pending['name'])
            if not any(r['name']==job['name'] for r in paid):
                elapsed=max(0.,prior-pending['prior_wall_s']-pending['elapsed_before_query_s'])
                complete=(out/job['name']/'complete.json').exists()
                raw=out/(job['name']+'_raw_receipt.json')
                row=read(raw) if raw.exists() else dict(name=job['name'],candidate=job['candidate'],
                    status='ok' if complete else 'infrastructure_failure',cost_s=elapsed)
                row['recovered']=True
                finish_job(job,row)
            else:(out/'pending.json').unlink()
        for job in jobs:
            if any(r['name']==job['name'] for r in paid):continue
            if cost()>=f['budget_s']:raise TimeoutError('one-hour pilot budget exhausted')
            if shutil.disk_usage(out).free<f['launch_free_bytes']:
                status='waiting_resources';reason='disk_growth_reserve';return
            idle=wait_for_gpu_idle(time.monotonic()+min(30.,f['budget_s']-cost()))
            if idle['status']!='idle':
                status='waiting_resources';reason='gpu_not_idle';return
            stage=job['name'];began=time.monotonic();process=None
            allowance=min(job['timeout_s'],f['budget_s']-cost())
            deadline=began+allowance
            pending=dict(name=job['name'],prior_wall_s=prior,elapsed_before_query_s=time.monotonic()-started)
            save(out/'pending.json',pending)
            row=dict(name=job['name'],candidate=job['candidate'],status='candidate_failed',expected_native_failure=native_failure(job['candidate']))
            try:
                source=Path(f['source_root']);cache=out/'cache'/job['name']
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                    TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(source)+':'+str(source/'scripts/streaming'),
                    VLLM_USE_V1='1',VLLM_CACHE_ROOT=str(cache/'vllm'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
                    TRITON_CACHE_DIR=str(cache/'triton'))
                with (out/(job['name']+'.log')).open('x') as log:
                    process=subprocess.Popen(job['argv'],cwd=str(out),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    workers[:]=[process_identity(process.pid)]
                    worker=workers[0]
                    durable=out/'oracle'/('attempt_'+Path(current).name)/f'q{jobs.index(job)+1:04d}.worker.json'
                    save(durable,dict(worker_pid=worker['pid'],worker_pgid=worker['pgid'],
                        worker_proc_start_ticks=worker['proc_start_ticks'],worker_boot_id=worker['boot_id']))
                    save(out/(job['name']+'_worker.json'),worker)
                    while process.poll() is None:
                        if time.monotonic()>=deadline-5.:
                            row['status']='candidate_timeout';break
                        time.sleep(max(0.,min(.5,deadline-5.-time.monotonic())))
                if row['status']!='candidate_timeout':
                    row['returncode']=process.returncode
                    if process.returncode==0:row['status']='ok'
                    elif row['expected_native_failure'] and (out/job['name']/'native_rejection.json').exists():
                        rejected=read(out/job['name']/'native_rejection.json')
                        if rejected==dict(reason=row['expected_native_failure'],gpu_initialized=False):row['status']='native_rejected'
            except Exception as exc:
                row.update(status='infrastructure_failure',reason=f'{type(exc).__name__}: {exc}')
            finally:
                try:
                    if process is not None:cleanup_group(process,timeout_s=min(5.,max(0.,deadline-time.monotonic()),max(0.,f['budget_s']-cost())))
                    if process is not None:
                        from h3_cache import cleanup_query_cache
                        idle=wait_for_gpu_idle(time.monotonic()+min(30.,max(0.,f['budget_s']-cost())))
                        row['gpu_idle_after']=idle
                        row['cache_cleanup']=cleanup_query_cache(out,cache,worker_exited=process.poll() is not None,
                                                                 gpu_idle=idle['status']=='idle')
                        if idle['status'] not in ('idle','budget_exhausted'):
                            row.update(status='infrastructure_failure',reason='GPU not idle after worker cleanup')
                except Exception as exc:
                    row.update(status='infrastructure_failure',reason=f'cleanup: {type(exc).__name__}: {exc}')
                workers.clear();row['cost_s']=time.monotonic()-began
                save(out/(job['name']+'_raw_receipt.json'),row)
            finish_job(job,row)
        status='complete'
    except BaseException as exc:reason=f'{type(exc).__name__}: {exc}'
    finally:
        done.set()
        if thread:thread.join(timeout=5)
        result=dict(status=status,reason=reason,cost_s=cost(),total_cost_s=cost(),query_count=len(paid),
                    completed_ids=[r['name'] for r in paid],workers=[],heartbeat_epoch=time.time(),cases=paid)
        save(out/'state.json',result)
        if status!='waiting_resources':save(out/'finished.json',result)
        (out/'report.md').write_text('# H3 Impromptu raw-input pilot\n\n'+json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--protocol',type=Path)
    p.add_argument('--prior-preparation',type=Path)
    p.add_argument('--cpu-validation',type=Path)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.out,a.protocol,a.prior_preparation,a.cpu_validation)
    else:run(a.out.resolve())
