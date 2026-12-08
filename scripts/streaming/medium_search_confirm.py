"""Fresh-process confirmations chosen from policy returns, within the E1 budget."""
import argparse
import copy
import json
import os
import signal
import time
from pathlib import Path
import subprocess

from analyze_interaction_matrix import checks, measured
from medium_search_supervisor import NATIVE, HISTORICAL_P90, containers, digest, read, self_check, verify, validate_rows
from toolbox_supervisor import run as run_jobs, save

METHODS = ('structure','coordinate_forward','smac')


def select_jobs(root):
    finished=read(root/'supervisor/finished.json')
    if not finished.get('table_complete') or finished.get('stopped'):
        raise ValueError('confirmations require a complete valid table')
    jobs_by_key={r['candidate']:j for r,j in zip(read(root/'mapping.json')[8:],read(root/'table_jobs.json'))}
    proposals=[]
    for block in (0,1):
        for seed in (0,1):
            for method in METHODS:
                name=f'{method}_b{block}_s{seed}'
                policy_path=root/'replay'/(name+'.json')
                policy=read(policy_path)
                key=policy['selected']
                if key is None or not any(r['key']==key and r.get('qualified') for r in policy['trace']):
                    raise ValueError('returned candidate was not qualified on training block')
                job=copy.deepcopy(jobs_by_key[key]);job['name']='confirm_'+name
                job['command'][job['command'].index('--out')+1]=str(root/job['name'])
                proposals.append(dict(method=method,seed=seed,block=block,candidate=key,job=job,
                                      policy_path=str(policy_path),policy_sha256=digest(policy_path)))
    return proposals


def _run(root,out):
    proposals=select_jobs(root)
    save(out/'jobs.json',proposals)
    identity=verify(root)
    previous_identity=read(root/'supervisor/identity.json')
    if {k:v['sha256'] for k,v in identity['weights'].items()}!={k:v['sha256'] for k,v in previous_identity['weights'].items()}:
        raise ValueError('confirmation weights differ from measured table')
    save(out/'identity.json',identity)
    save(out/'runner_identity.json',dict(path=str(Path(__file__).resolve()),sha256=digest(__file__)))
    table_progress=read(root/'supervisor/progress.json')
    prior=sum(r['wall_s'] for r in table_progress)
    max_cost=max(list(HISTORICAL_P90.values())+[r['wall_s'] for r in table_progress])
    progress=[];stopped=None
    try:
        for i,p in enumerate(proposals):
            reserve=(len(proposals)-i-1)*max_cost
            remaining=43200-prior-sum(r['wall_s'] for r in progress)-reserve
            if remaining<=0:
                stopped='remaining budget cannot preserve subsequent confirmations';break
            before=containers();job=p['job'];target=out/job['name']
            run_jobs([job],target,max_wall_s=min(remaining,job['timeout_s']))
            row=read(target/'progress.json')[0]
            leftovers=containers()-before
            if leftovers:
                row['container_cleanup']={name:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=30).returncode for name in sorted(leftovers)}
                stopped='container remained after confirmation exit'
            result=dict(method=p['method'],seed=p['seed'],block=p['block'],candidate=p['candidate'],**row)
            if row['status']=='ok':
                data=measured('minddrive',root/job['name'])
                reference=measured('minddrive',root/f'table_b{p["block"]}_{NATIVE}')
                result['loss']=validate_rows(root,data)
                result.update(checks('minddrive',data,reference))
                result['self_check']=self_check(data)
                result['qualified']=result['bounded']
                result['record_sha256']=digest(root/job['name']/'evaluation/records.json')
            else:
                stopped=stopped or 'confirmation process failed; diagnose before continuing'
            progress.append(result);max_cost=max(max_cost,result['wall_s'])
            save(out/'progress.json',progress)
            print(json.dumps(dict(confirmation=i+1,candidate=p['candidate'],qualified=result.get('qualified'),wall_s=row['wall_s'])),flush=True)
            if stopped:break
    except BaseException as error:
        stopped=type(error).__name__+': '+str(error)
        # Terminate only this job's process group and new containers on host failure.
        if 'target' in locals() and (target/'active.json').exists():
            active=read(target/'active.json')
            try:os.killpg(active['pid'],signal.SIGTERM)
            except ProcessLookupError:pass
            if not (target/'progress.json').exists():
                save(target/'progress.json',[dict(name=p['job']['name'],status='invalid',wall_s=max(0,time.time()-active['started_epoch']))])
        if 'before' in locals():
            try:
                cleanup={name:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=30).returncode for name in containers()-before}
                save(out/'cleanup.json',cleanup)
            except Exception as exc:save(out/'cleanup.json',dict(error=str(exc)))
        # Include the generic supervisor's paid process if post-run validation failed.
        if 'target' in locals() and (target/'progress.json').exists():
            row=read(target/'progress.json')[0]
            if not any(r['name']==row['name'] for r in progress):
                progress.append(dict(method=p['method'],seed=p['seed'],block=p['block'],candidate=p['candidate'],**row,error=stopped))
                save(out/'progress.json',progress)
    result=dict(completed=len(progress),scheduled=12,stopped=stopped,
                confirmation_cost_s=sum(r['wall_s'] for r in progress),
                total_campaign_cost_s=prior+sum(r['wall_s'] for r in progress),
                all_executed=len(progress)==12 and not stopped)
    save(out/'finished.json',result);print(json.dumps(result),flush=True)
    return result


def run(root):
    out=root/'confirmation';out.mkdir(exist_ok=False)
    try:return _run(root,out)
    except BaseException as error:
        result=dict(all_executed=False,completed=0,scheduled=12,stopped=type(error).__name__+': '+str(error))
        save(out/'finished.json',result);print(json.dumps(result),flush=True)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    result=run(a.root.resolve())
    if not result['all_executed']:raise SystemExit(1)
