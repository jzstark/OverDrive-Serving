"""Run the frozen automatic configuration on the five-scene input expansion."""
import argparse
import copy
import json
from pathlib import Path
import time
from statistics import mean
from collections import defaultdict
from search_space_batch import snapshot,ROOT
from toolbox_supervisor import run,save
from analyze_decode_tools import trajectory,error
from safeauto_certificate_batch import sha


def read(p):return json.loads(p.read_text())


def analyze(out,inputs):
    end=read(out/'supervisor/finished.json')
    if not end['all_ok']:
        result=dict(status='incomplete',processes=end);save(out/'result.json',result);return result
    meta=read(inputs/'manifest.json');data={};expected={(i,r) for i in range(len(meta['frames'])) for r in (0,1)}
    for name in ('hf','vllm','selected'):
        rows=[r for r in read(out/name/'records.json') if r['repeat']>=0]
        data[name]={(r['index'],r['repeat']):r for r in rows}
        assert len(rows)==len(expected) and set(data[name])==expected
    comparisons=[]
    for i,frame in enumerate(meta['frames']):
        target=trajectory(read(inputs/f"frame_{frame['frame_id']}.json")['target_text'])
        for repeat in (0,1):
            texts={n:trajectory(rows[i,repeat]['text']) for n,rows in data.items()}
            comparisons.append(dict(index=i,repeat=repeat,scene=frame['scene_id'],
                parsed={n:len(t)==6 for n,t in texts.items()},
                to_label={n:error(t,target) for n,t in texts.items()},
                selected_to_hf=error(texts['selected'],texts['hf']),selected_to_vllm=error(texts['selected'],texts['vllm']),
                vllm_to_hf=error(texts['vllm'],texts['hf'])))
    byscene=defaultdict(list)
    for r in comparisons:
        if r['repeat']==0:byscene[r['scene']].append(r)
    groups=[]
    for scene,rows in byscene.items():
        common=[r for r in rows if all(v is not None for v in r['to_label'].values())]
        groups.append(dict(scene=scene,frames=len(rows),common_parsed=len(common),
            mean_label_error_m={n:mean(r['to_label'][n] for r in common) if common else None for n in data},
            above_half_m_vs_hf=sum(r['selected_to_hf'] is None or r['selected_to_hf']>.5 for r in rows),
            above_half_m_vs_vllm=sum(r['selected_to_vllm'] is None or r['selected_to_vllm']>.5 for r in rows)))
    result=dict(status='complete',frames=len(meta['frames']),scenes=groups,
        mean_ms={n:mean(r['wall_ms'] for r in rows.values()) for n,rows in data.items()},
        repeated_exact={n:sum(rows[i,0]['tokens']==rows[i,1]['tokens'] for i in range(len(meta['frames']))) for n,rows in data.items()},
        comparisons=comparisons,process_s=sum(r['wall_s'] for r in end['records']),
        scope='171 unique physical frames from five new development scenes; HF timing is generate only; no independent-scene risk certificate',
        freeze_sha256=sha(out/'frozen.json'))
    # Separate the first unique-image pass from the subsequent warmed-input
    # measurements. The queued execution snapshot and its outputs stay intact.
    first={'hf':[r for r in read(out/'hf/records.json') if r['repeat']==-1],
           'vllm':read(out/'vllm/references.json'),'selected':read(out/'selected/references.json')}
    assert all(len(rows)==len(meta['frames']) for rows in first.values())
    first_rows=[]
    for i,frame in enumerate(meta['frames']):
        target=trajectory(read(inputs/f"frame_{frame['frame_id']}.json")['target_text'])
        paths={name:trajectory(rows[i]['text']) for name,rows in first.items()}
        first_rows.append(dict(index=i,scene=frame['scene_id'],
            to_label={name:error(path,target) for name,path in paths.items()},
            selected_to_hf=error(paths['selected'],paths['hf']),
            selected_to_vllm=error(paths['selected'],paths['vllm'])))
    result['first_pass']=dict(comparisons=first_rows,
        tokens_equal_to_warmed={name:sum(rows[i]['tokens']==data[name][i,0]['tokens'] for i in range(len(rows))) for name,rows in first.items()})
    save(out/'result.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();root=a.run.resolve()
    deadline=read(root/'safeauto_supervisor/progress.json')[0]['started_epoch']+18*3600
    out=root/'impromptu_expanded';out.mkdir();inputs=root/'impromptu_new_inputs'
    while not (root/'agents/impromptu_guided_0/result.json').exists() or not (inputs/'frames.json').exists():
        if time.time()>deadline:raise RuntimeError('campaign deadline')
        save(out/'waiting.json',dict(phase='waiting_for_selection_and_inputs',heartbeat=time.time()));time.sleep(5)
    selected=read(root/'agents/impromptu_guided_0/result.json')['curve'][-1]['selected']
    ref=read(root/'impromptu_space.json')['reference'];assert selected is not None
    source=snapshot(out/'source');scripts=source/'scripts/streaming';original={j['name']:j for j in read(root/'impromptu_jobs.json')}
    jobs=[]
    env=dict(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(source)+':'+str(scripts))
    jobs.append(dict(name='hf',command=['/home/stark/Tools/anaconda3/envs/impromptu/bin/python',str(scripts/'impromptu_expanded_hf.py'),'--inputs',str(inputs),'--out',str(out/'hf')],
                     cwd=str(ROOT),env=env,timeout_s=2400))
    for name,key in [('vllm',ref),('selected',selected)]:
        old='impromptu_b0_'+key;job=copy.deepcopy(original[old]);command=[]
        replacements={str(root/old):str(out/name),str(root/'source_impromptu/scripts/streaming/impromptu_engine_probe.py'):str(scripts/'impromptu_engine_probe.py'),
                      str(root/'source_impromptu/source_manifest.json'):str(source/'source_manifest.json')}
        for x in job['command']:command.append(replacements.get(x,x))
        command+=['--inputs',str(inputs),'--frames',str(inputs/'frames.json'),'--repeats','2']
        job.update(name=name,command=command,timeout_s=2400,needs=[] if name=='vllm' else ['vllm'])
        job['env'].update(env,VLLM_CACHE_ROOT=str(out/'cache'/name/'vllm'),TORCHINDUCTOR_CACHE_DIR=str(out/'cache'/name/'inductor'),TRITON_CACHE_DIR=str(out/'cache'/name/'triton'))
        jobs.append(job)
    hashes={str(p):sha(p) for p in inputs.iterdir() if p.is_file()}
    save(out/'frozen.json',dict(selected=selected,selection_sha256=sha(root/'agents/impromptu_guided_0/result.json'),input_sha256=hashes,
        source_manifest=read(source/'source_manifest.json'),jobs=jobs,epoch=time.time(),model_scope='HF and vLLM references separate'))
    while not (root/'numeric_certificate/complete.json').exists():
        if time.time()>deadline:raise RuntimeError('campaign deadline')
        save(out/'waiting.json',dict(phase='waiting_for_prior_GPU_queue',heartbeat=time.time()));time.sleep(5)
    prior=root/'numeric_certificate/supervisor/finished.json'
    if prior.exists() and any(r['status']=='timeout' for r in read(prior)['records']):raise RuntimeError('GPU timeout cleanup requires inspection')
    for name,h in hashes.items():assert sha(Path(name))==h
    run(jobs,out/'supervisor',min(7200,max(.001,deadline-time.time())))
    result=analyze(out,inputs);save(out/'complete.json',dict(status=result['status'],epoch=time.time()))


if __name__=='__main__':main()
