"""H3 development-only full-domain search, gated by the registered pilot."""
import argparse
from collections import defaultdict,deque
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from g3_resume_search import read,save,sha,ReplayOracle,ReplayMismatch
from h1_followup_campaign import attempt_wall
from h3_impromptu_domain import counts,identity,native_start
from h3_pilot import HF,VLLM,package_versions
from h3_search_policies import expanded_program,run_search

ROOT=Path(__file__).resolve().parents[2]
METHODS=('overdrive','coordinate_forward','smac_restart')


class BudgetEnd(BaseException):pass
class ResourceWait(BaseException):pass


def development_inputs(inputs,count=32):
    """Round-robin exposed scenes, preserving their existing catalog order."""
    manifest=read(inputs/'manifest.json');by_scene=defaultdict(deque)
    for item in manifest['frames']:by_scene[item['scene_id']].append(item)
    selected=[];identities=set();sources=[]
    while any(by_scene.values()) and len(selected)<count:
        for scene in sorted(by_scene):
            if not by_scene[scene]:continue
            item=by_scene[scene].popleft();path=inputs/f"frame_{item['frame_id']}.json";row=read(path)
            raw=Path(row['source_image']);key=(str(raw.resolve()),row['source_image_sha256'])
            if key in identities:continue
            if sha(raw)!=row['source_image_sha256']:raise ValueError('development raw-image mismatch')
            if (row['sample_id'],row['scene_id'])!=(item['sample_id'],scene):raise ValueError('development catalog mismatch')
            identities.add(key);selected.append(row);sources.append(path)
            if len(selected)==count:break
    if len(selected)!=count:raise ValueError('insufficient unique exposed development inputs')
    return selected,sources


def pilot_gate(pilot):
    path=pilot/'finished.json'
    if not path.exists():return 'waiting_pilot'
    finished=read(path)
    if finished['status']!='complete':raise ValueError('H3 pilot did not complete successfully')
    rows={r['name']:r for r in finished['cases']}
    for name in ('hf_native','vllm_native','native_alias','template_fp8','ngram'):
        if rows.get(name,{}).get('status')!='ok':raise ValueError('pilot binding failed: '+name)
    if rows.get('invalid_lookup',{}).get('status')!='native_rejected':raise ValueError('pilot native guard not validated')
    if not rows['native_alias'].get('native_alias_exact'):raise ValueError('pilot inactive alias not validated')
    if not all(rows[n].get('self_exact') for n in ('hf_native','vllm_native')):raise ValueError('pilot native replay failed')
    return 'ready'


def prepare(out,pilot,protocol):
    started=time.monotonic();out=out.resolve();pilot=pilot.resolve();out.mkdir(parents=True,exist_ok=False)
    pf=read(pilot/'frozen.json');controller=out/'controller';controller.mkdir()
    for path in Path(__file__).resolve().parent.glob('*.py'):shutil.copy2(path,controller/path.name)
    inputs=ROOT/'runs/streaming/interaction_20261103/impromptu_new_inputs'
    records,record_sources=development_inputs(inputs)
    spec=read(pilot/'spec.json');spec['records']=records
    spec['input_selection']='32 unique already-exposed images, round-robin sorted scenes in existing manifest order'
    save(out/'spec.json',spec);shutil.copy2(protocol,out/'protocol.md')
    program_path=ROOT/'scripts/streaming/program_descriptions/impromptu.json'
    save(out/'program.json',expanded_program(read(program_path)));save(out/'domain_counts.json',counts())
    files=list(controller.glob('*.py'))+[out/'spec.json',out/'protocol.md',out/'program.json',out/'domain_counts.json',
        pilot/'frozen.json',pilot/'inventory.json',pilot/'spec.json',program_path,inputs/'manifest.json']+record_sources
    frozen=dict(seed=2026111603,queries=200,method_seconds=12*3600,total_seconds=36*3600,
        method_order=list(METHODS),pilot=str(pilot),worker_source=pf['source_root'],inventory=str(pilot/'inventory.json'),
        runtime_manifest=pf['runtime_manifest'],pythons=dict(hf_native=HF,vllm=VLLM),job_seconds=600,
        reserve_bytes=25*2**30,launch_free_bytes=27*2**30,
        data_role='already exposed development; independent qualification remains unavailable',
        source_sha256={str(p):sha(p) for p in files},pilot_source_sha256=deepcopy(pf['source_sha256']),
        preparation_s=time.monotonic()-started,prepared_epoch=time.time(),
        preparation_charging='shared CPU preparation charged one third to each method; pilot is separately reported setup')
    save(out/'frozen.json',frozen)
    tasks=[]
    for method in METHODS:
        task_root=out/method;task_root.mkdir()
        tasks.append(dict(id='h3_'+method,root=str(task_root),terminal=str(task_root/'finished.json'),
            argv=['/usr/bin/env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1',sys.executable,
                str(controller/'h3_search_campaign.py'),'run','--out',str(out),'--method',method],
            cwd=str(out),timeout_s=12*3600,max_attempts=3,requires=['h3_impromptu_pilot'],
            source_sha256={str(out/'frozen.json'):sha(out/'frozen.json')}))
    save(out/'tasks.json',tasks)


def verify(out):
    f=read(out/'frozen.json');auth=read(out/'authorization.json')
    if auth.get('approved') is not True or auth.get('freeze_sha256')!=sha(out/'frozen.json'):raise ValueError('H3 search authorization mismatch')
    for path,digest in {**f['source_sha256'],**f['pilot_source_sha256']}.items():
        if sha(path)!=digest:raise ValueError('H3 frozen identity changed: '+path)
    return f


def run(out,method):
    began=time.monotonic();f=read(out/'frozen.json');folder=out/method
    current=os.environ.get('H_SUPERVISOR_ATTEMPT_DIR');attempts=os.environ.get('H_SUPERVISOR_TASK_ATTEMPTS')
    if not current or not attempts:raise ValueError('H3 requires supervised attempt clocks')
    prior=attempt_wall(attempts,current);preparation=f['preparation_s']/len(METHODS)
    paid=read(folder/'paid.json') if (folder/'paid.json').exists() else []
    done=threading.Event();oracle=None;result=None;status='blocked';reason=None
    def cost():return preparation+prior+time.monotonic()-began
    def heartbeat():
        while not done.is_set():
            workers=[]
            if oracle is not None:
                for path in oracle.root.glob('q*.worker.json'):
                    row=read(path)
                    workers.append(dict(pid=row.get('worker_pid'),pgid=row.get('worker_pgid'),
                        proc_start_ticks=row.get('worker_proc_start_ticks'),boot_id=row.get('worker_boot_id')))
            save(folder/'state.json',dict(status='running',heartbeat_epoch=time.time(),workers=workers,
                cost_s=cost(),query_count=len(paid),completed_ids=[r['observation_id'] for r in paid]))
            done.wait(3)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        verify(out)
        if pilot_gate(Path(f['pilot']))!='ready':status='waiting_resources';reason='waiting_pilot';return
        if shutil.disk_usage(folder).free<f['launch_free_bytes']:status='waiting_resources';reason='disk_growth_reserve';return
        from driver_runtime import runtime_environment
        os.environ.update(runtime_environment(f['runtime_manifest']))
        inventory=read(f['inventory'])
        for name,python in [('hf',HF),('vllm',VLLM)]:
            if package_versions(python)!=inventory['packages'][name]:raise ValueError('worker package identity changed')
        for item in inventory['model_processor']:
            path=Path(item['path']);stat=path.stat()
            if (stat.st_size,stat.st_mtime_ns,str(path.resolve()))!=(item['bytes'],item['mtime_ns'],item['resolved']) or sha(path)!=item['sha256']:
                raise ValueError('model/processor identity changed')
        for path,digest in inventory['upstream_python_sha256'].items():
            if sha(path)!=digest:raise ValueError('canonicalizer source identity changed')
        for row in read(out/'spec.json')['records']:
            if sha(row['source_image'])!=row['source_image_sha256']:raise ValueError('raw input identity changed')
        pending=folder/'pending.json'
        if pending.exists():
            request=read(pending)
            if not any(r['observation_id']==request['observation_id'] for r in paid):
                receipt=Path(request['receipt_path'])
                if receipt.exists() and read(receipt).get('status')!='running':row=read(receipt)
                else:row=dict(candidate=request['candidate'],status='infrastructure_failure',qualified=False,loss=None,
                    event_sample_ids=None,cost_s=max(0.,prior-request['prior_wall_s']-request['elapsed_before_query_s']),
                    reason='interrupted owned query; wrapper time retained')
                row['observation_id']=request['observation_id'];paid.append(row);save(folder/'paid.json',paid)
            pending.unlink()
        if cost()>=f['method_seconds'] or len(paid)>=f['queries']:
            status='complete';reason='cost_or_query_budget';return
        from h3_raw_oracle import RawInputOracle
        attempt=folder/'oracle'/('attempt_'+Path(current).name)
        oracle=RawInputOracle(attempt,spec=out/'spec.json',source_root=f['worker_source'],pythons=f['pythons'],
                              job_seconds=f['job_seconds'],reserve_bytes=f['reserve_bytes'])
        if paid:
            anchor=paid[0]
            if anchor['candidate']!=native_start() or not anchor['qualified']:raise ValueError('own paid native anchor failed')
            oracle.restore_native(anchor['output'])
        old=deepcopy(paid)
        def live(candidate,remaining):
            allowance=min(remaining,f['method_seconds']-cost())
            if allowance<=0 or len(paid)>=f['queries']:raise BudgetEnd()
            if shutil.disk_usage(folder).free<f['launch_free_bytes']:raise ResourceWait('disk_growth_reserve')
            oid=f'h3_{method}_{len(paid)+1:04d}'
            request=dict(observation_id=oid,candidate=candidate,prior_wall_s=prior,elapsed_before_query_s=time.monotonic()-began,
                receipt_path=str(attempt/f'q{oracle.index+1:04d}_{identity(candidate)[:12]}.receipt.json'))
            save(pending,request)
            row=oracle(candidate,allowance);row['observation_id']=oid;row['campaign_cost_s']=cost()
            paid.append(row);save(folder/'paid.json',paid);pending.unlink()
            return row
        replay=ReplayOracle(old,live,{r['observation_id'] for r in old if r['status']=='infrastructure_failure'})
        decisions=[]
        def record_decision(value):
            decisions.append(value)
            save(folder/('decisions_'+Path(current).name+'.json'),decisions)
        result=run_search(method,replay,program=read(out/'program.json'),seed=f['seed'],queries=f['queries'],
            seconds=f['method_seconds'],out=folder/('smac_'+Path(current).name),on_decision=record_decision)
        if replay.cursor!=len(old):raise ReplayMismatch('H3 history not fully replayed')
        save(folder/'controller_result.json',result)
        reason=result['stop_reason'];status='retryable' if reason=='infrastructure_failure' else 'complete'
    except BudgetEnd:status='complete';reason='cost_or_query_budget'
    except ResourceWait as exc:status='waiting_resources';reason=str(exc)
    except BaseException as exc:status='blocked';reason=f'{type(exc).__name__}: {exc}'
    finally:
        done.set();thread.join(timeout=5)
        good=[r for r in paid if r['qualified']]
        terminal=dict(status=status,reason=reason,cost_s=cost(),total_cost_s=cost(),method=method,
            query_count=len(paid),completed_ids=[r['observation_id'] for r in paid],trace=paid,
            selected=min(good,key=lambda r:r['loss']) if good else None,workers=[],heartbeat_epoch=time.time(),
            data_role=f['data_role'],independent_qualification=False)
        save(folder/'state.json',terminal)
        if status in ('complete','blocked'):save(folder/'finished.json',terminal)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',type=Path);p.add_argument('--protocol',type=Path);p.add_argument('--method',choices=METHODS)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.out,a.pilot,a.protocol)
    else:run(a.out.resolve(),a.method)
