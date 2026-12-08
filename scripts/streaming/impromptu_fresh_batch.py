"""Confirm selected tools on unique images without previous-pass prefix hits."""
import argparse
import copy
import json
from pathlib import Path
from statistics import mean, median
import time
from search_space_batch import snapshot
from toolbox_supervisor import run, save
from safeauto_certificate_batch import sha
from analyze_decode_tools import trajectory, error


def read(p):return json.loads(p.read_text())


def analyze(out, inputs):
    finished=read(out/'supervisor/finished.json')
    if not finished['all_ok']:
        result=dict(status='incomplete',processes=finished)
        save(out/'result.json',result);return result
    meta=read(inputs/'manifest.json');n=len(meta['frames'])
    data={name:read(out/name/'records.json') for name in ('native','ngram','selected')}
    expected={(i,r) for i in range(n) for r in (0,1)}
    for rows in data.values():
        assert len(rows)==len(expected) and {(r['index'],r['repeat']) for r in rows}==expected
    indexed={name:{(r['index'],r['repeat']):r for r in rows} for name,rows in data.items()}
    assert all(rows[0,k]['cached_tokens']==0 for rows in indexed.values() for k in (0,1)), 'prior-pass prefix cache survived reset'
    summary={name:dict(mean_ms=mean(r['wall_ms'] for r in rows),median_ms=median(r['wall_ms'] for r in rows),
        mean_cached_tokens=mean(r['cached_tokens'] for r in rows),max_cached_tokens=max(r['cached_tokens'] for r in rows),
        repeated_exact=sum(indexed[name][i,0]['tokens']==indexed[name][i,1]['tokens'] for i in range(n)),
        by_repeat=[dict(repeat=k,mean_ms=mean(r['wall_ms'] for r in rows if r['repeat']==k),
                        first_cached_tokens=indexed[name][0,k]['cached_tokens']) for k in (0,1)]) for name,rows in data.items()}
    comparisons=[]
    for i,frame in enumerate(meta['frames']):
        target=trajectory(read(inputs/f"frame_{frame['frame_id']}.json")['target_text'])
        for k in (0,1):
            paths={name:trajectory(rows[i,k]['text']) for name,rows in indexed.items()}
            comparisons.append(dict(index=i,repeat=k,scene=frame['scene_id'],
                to_label={name:error(path,target) for name,path in paths.items()},
                selected_to_native=error(paths['selected'],paths['native']),
                ngram_to_native=error(paths['ngram'],paths['native'])))
    result=dict(status='complete',frames=n,summary=summary,comparisons=comparisons,
        process_s=sum(r['wall_s'] for r in finished['records']),freeze_sha256=sha(out/'frozen.json'),
        scope='unique-image canonical requests; cache cleared before each block, native within-block caching enabled; excludes upstream CPU preparation')
    save(out/'result.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();root=a.run.resolve()
    deadline=read(root/'safeauto_supervisor/progress.json')[0]['started_epoch']+18*3600
    out=root/'impromptu_fresh';out.mkdir();inputs=root/'impromptu_new_inputs'
    selected=read(root/'impromptu_expanded/frozen.json')['selected']
    source=snapshot(out/'source');original={j['name']:j for j in read(root/'impromptu_jobs.json')}
    jobs=[]
    for name,key in [('native','bf16_0_0_2_4'),('ngram','bf16_0_16_2_4'),('selected',selected)]:
        old='impromptu_b0_'+key;job=copy.deepcopy(original[old])
        replacements={str(root/old):str(out/name),
            str(root/'source_impromptu/scripts/streaming/impromptu_engine_probe.py'):str(source/'scripts/streaming/impromptu_engine_probe.py'),
            str(root/'source_impromptu/source_manifest.json'):str(source/'source_manifest.json')}
        job['command']=[replacements.get(x,x) for x in job['command']]+[
            '--inputs',str(inputs),'--frames',str(inputs/'frames.json'),'--repeats','2','--fresh-input-blocks']
        job.update(name=name,timeout_s=1200,needs=[] if name=='native' else ['native'])
        job['env'].update(PYTHONPATH=str(source)+':'+str(source/'scripts/streaming'),
            VLLM_CACHE_ROOT=str(out/'cache'/name/'vllm'),TORCHINDUCTOR_CACHE_DIR=str(out/'cache'/name/'inductor'),
            TRITON_CACHE_DIR=str(out/'cache'/name/'triton'))
        jobs.append(job)
    hashes={str(p):sha(p) for p in inputs.iterdir() if p.is_file()}
    save(out/'frozen.json',dict(selected=selected,input_sha256=hashes,jobs=jobs,epoch=time.time(),
        source_manifest=read(source/'source_manifest.json')))
    while not (root/'impromptu_expanded/complete.json').exists():
        if time.time()>deadline:raise RuntimeError('campaign deadline')
        save(out/'waiting.json',dict(phase='waiting_for_prior_GPU_queue',heartbeat=time.time()));time.sleep(5)
    prior=root/'impromptu_expanded/supervisor/finished.json'
    if prior.exists() and any(r['status']=='timeout' for r in read(prior)['records']):
        raise RuntimeError('prior GPU timeout requires cleanup inspection')
    if prior.exists() and read(prior)['all_ok']:
        from impromptu_expanded_batch import analyze as analyze_expanded
        analyze_expanded(root/'impromptu_expanded',inputs)
    for name,h in hashes.items():assert sha(Path(name))==h
    run(jobs,out/'supervisor',min(3600,max(.001,deadline-time.time())))
    result=analyze(out,inputs);save(out/'complete.json',dict(status=result['status'],epoch=time.time()))


if __name__=='__main__':main()
