"""Queue fresh confirmations automatically after all matrix/search tasks finish."""
import argparse
import copy
import json
from pathlib import Path
import time
from toolbox_supervisor import run,save
from analyze_interaction_matrix import measured,checks
from statistics import mean


def read(p):return json.loads(p.read_text())


def analyze(root):
    selected=read(root/'confirmation_selection.json');mapping=read(root/'confirmation_mapping.json')
    progress={r['name']:r for r in read(root/'confirmation_supervisor/progress.json')};results=[]
    for part in selected:
        refkey=read(root/(part+'_space.json'))['reference'];refname=f'{part}_confirm_'+refkey
        if progress.get(refname,{}).get('status')!='ok':continue
        reference=measured(part,root/refname)
        for item in mapping:
            if item['part']!=part:continue
            exe=progress.get(item['name'],{})
            row=dict(**item,status=exe.get('status','not_run'),cost_s=exe.get('wall_s'))
            if row['status']=='ok':
                data=measured(part,root/item['name']);row.update(loss=mean(r['wall_ms'] for r in data),**checks(part,data,reference))
            results.append(row)
    save(root/'confirmation_results.json',results)
    return results


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--analyze-only',action='store_true');a=p.parse_args();root=a.run.resolve()
    if a.analyze_only:
        analyze(root);return
    first=read(root/'safeauto_supervisor/progress.json')[0]['started_epoch'];deadline=first+18*3600
    required=['matrix_queue_complete.json','postprocess_complete.json','agents/complete.json']
    while not all((root/p).exists() for p in required):
        if time.time()>=deadline:raise RuntimeError('campaign deadline')
        save(root/'confirmation_status.json',dict(waiting_for=[p for p in required if not (root/p).exists()],heartbeat=time.time()))
        time.sleep(5)
    selected={};jobs=[];mapping=[]
    for part in ('safeauto','impromptu','minddrive'):
        table=read(root/(part+'_table.json'));ref=table['catalog']['reference'];choices=[dict(key=ref,method='reference')]
        replay=read(root/(part+'_replay/results.json'));agents=read(root/'agents/results.json')
        for method in ('joint','smac','coordinate_forward','coordinate_reverse','ordinary','guided','fixed','random'):
            pool=agents if method in ('ordinary','guided') else replay
            matches=[r for r in pool if r['method']==method and r['seed']==0 and r['block']==0 and r.get('part',part)==part]
            if matches and matches[0]['curve']:
                key=matches[0]['curve'][-1]['selected']
                if key is not None and key not in [r['key'] for r in choices]:choices.append(dict(key=key,method=method))
        selected[part]=choices[:8]
        original=read(root/(part+'_jobs.json'));lookup={r['name']:r for r in original}
        for item in selected[part]:
            old=f'{part}_b0_'+item['key'];job=copy.deepcopy(lookup[old]);name=f'{part}_confirm_'+item['key']
            oldout=str(root/old);newout=str(root/name)
            job['name']=name;job['command']=[newout if x==oldout else x for x in job['command']]
            if part=='safeauto':
                spec=read(root/'safeauto_spec.json');spec['sample_ids']=['0','3','6','12']
                save(root/'safeauto_confirm_spec.json',spec)
                job['command']=[str(root/'safeauto_confirm_spec.json') if x==str(root/'safeauto_spec.json') else x for x in job['command']]
            jobs.append(job);mapping.append(dict(name=name,part=part,candidate=item['key'],selected_by=item['method']))
    save(root/'confirmation_selection.json',selected);save(root/'confirmation_jobs.json',jobs);save(root/'confirmation_mapping.json',mapping)
    remaining=min(7200,deadline-time.time())
    if remaining<=0:raise RuntimeError('campaign deadline')
    run(jobs,root/'confirmation_supervisor',remaining)
    results=analyze(root)
    save(root/'confirmation_complete.json',dict(epoch=time.time(),runs=len(results)))


if __name__=='__main__':main()
