"""Freeze unused source groups, then locally evaluate one fixed exact-reuse candidate."""
import argparse
import hashlib
import json
import random
import secrets
import shutil
from pathlib import Path
from toolbox_supervisor import run, save

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()


def group(video): return Path(video).stem.rsplit('_',1)[0]


def prepare(out):
    out.mkdir()
    spec=json.loads((ROOT/'runs/streaming/toolbox_20261030/safeauto_spec.json').read_text())
    upstream=Path(spec['upstream']);folder=upstream/'data/conversation/bddx'
    old=folder/'conversation_bddx_eval_rag_top2.json'
    new=folder/'conversation_bddx_train_rag_top2.json'
    seen={group(v) for r in json.loads(old.read_text()) for v in r['video']}
    pool={};missing=[]
    for row in sorted(json.loads(new.read_text()),key=lambda r:int(r['id'])):
        if any(group(v) in seen for v in row['video']): continue
        if any(not (upstream/v).is_file() for v in row['video']):
            missing.append(row['id']);continue
        pool.setdefault(group(row['video'][-1]),row)
    assert len(pool)>=119
    seed=secrets.randbits(64)
    chosen=random.Random(seed).sample(sorted(pool),119)
    source=out/'source';source.mkdir()
    files=['safeauto_toolbox_worker.py','toolbox_registry.py','planner_v0_core.py',
           'prefix_kv_reuse.py','safeauto_certificate_batch.py','finite_population_certificate.py']
    for name in files: shutil.copy2(ROOT/'scripts/streaming'/name,source/name)
    spec.update(conversation=str(new),conversation_sha256=sha(new),
        sample_ids=[pool[g]['id'] for g in chosen],
        source='frozen finite pool of previously unused BDDX training-source groups; relative fidelity only')
    videos={v for g in chosen for v in pool[g]['video']}
    spec['video_files']={v:dict(bytes=(upstream/v).stat().st_size,sha256=sha(upstream/v)) for v in sorted(videos)}
    save(source/'spec.json',spec)
    weights={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(Path(spec['model_path']).iterdir())
             if p.is_file() and p.suffix in ('.bin','.safetensors','.json')}
    save(out/'frozen.json',dict(pool=[dict(group=g,id=r['id'],videos=r['video']) for g,r in sorted(pool.items())],
        excluded_groups=sorted(seen),missing_requests=missing,sampling_seed=seed,
        sampled_groups=chosen,n=119,beta=.05,alpha=.025,
        measure='any answer/token/pixel/RNG mismatch in either repeat; repeats form one group event',
        distribution='uniform over fixed one-request-per-unused-target-group finite pool; deterministic seed 3010+id',
        source_sha256={old.name:sha(old),new.name:sha(new)},
        code_sha256={p.name:sha(p) for p in sorted(source.iterdir())},weights=weights,
        candidate_options=['feature_reuse','prefix_kv'],baseline_options=[],request_video=True,
        inference='greedy FP16; original random video flip retained; no label-based quality claim',
        stop='no sample replacement or candidate repair; timeout/resource error blocks certification'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=['prepare','run'],required=True);a=p.parse_args();out=a.out.resolve()
    if a.phase=='prepare': prepare(out);return
    frozen=json.loads((out/'frozen.json').read_text());source=out/'source'
    for name,h in frozen['code_sha256'].items(): assert sha(source/name)==h
    spec=json.loads((source/'spec.json').read_text());assert sha(Path(spec['conversation']))==spec['conversation_sha256']
    for v,info in spec['video_files'].items():assert sha(Path(spec['upstream'])/v)==info['sha256']
    for name,info in frozen['weights'].items():assert sha(Path(spec['model_path'])/name)==info['sha256']
    jobs=[]
    for name,opts in [('native',[]),('reuse',['feature_reuse','prefix_kv'])]:
        jobs.append(dict(name=name,needs=[] if name=='native' else ['native'],command=[
            '/home/stark/Tools/anaconda3/envs/safeauto/bin/python',str(source/'safeauto_toolbox_worker.py'),
            '--out',str(out/name),'--spec',str(source/'spec.json'),'--options',json.dumps(opts),'--request-video'],
            cwd=str(ROOT),env=dict(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                TOKENIZERS_PARALLELISM='false',LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib'),timeout_s=2400))
    run(jobs,out/'supervisor')


if __name__=='__main__': main()
