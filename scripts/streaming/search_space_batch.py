"""Registered, serial development matrix with immutable source provenance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'runs/streaming'
PYTHON = '/home/stark/Tools/anaconda3/envs/impromptu-vllm/bin/python'


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def snapshot(path):
    path.mkdir(parents=True)
    names = subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'], cwd=ROOT, text=True).splitlines()
    files = {}
    for name in sorted(set(names)):
        source = ROOT/name
        if source.suffix not in ('.py','.json','.md','.sh','.yaml','.yml','.toml') or not source.is_file():
            continue
        target = path/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (path/'working.diff').write_bytes(subprocess.check_output(['git','diff','HEAD','--binary'], cwd=ROOT))
    save(path/'source_manifest.json', dict(base_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),files=files))
    return path


def minddrive_command(source, name, kind, seed):
    capture = 'minddrive_service_capture_v1'
    upstream = Path('/home/stark/Code/overdrive_upstream')
    mounts = [(source,'/opt/OverDrive_src','ro'), (RESULTS,'/results','rw'),
        (upstream/'Bench2Drive','/opt/Bench2Drive','ro'),
        (upstream/'MindDrive/data','/opt/MindDrive/data','ro'),
        (upstream/'MindDrive/ckpts','/opt/MindDrive/ckpts','ro'),
        (upstream/'MindDrive/Bench2DriveZoo/ckpts','/opt/MindDrive/Bench2DriveZoo/ckpts','ro'),
        (upstream/'MindDrive/team_code','/opt/MindDrive/Bench2DriveZoo/team_code','ro'),
        (RESULTS/capture/'upstream/team_code/minddrive_b2d_agent.py','/opt/MindDrive/team_code/minddrive_b2d_agent.py','ro')]
    cmd = ['docker','run','--rm','--name','overdrive-search-'+name,'--network','none','--gpus','all',
        '--user','1000:1000','--read-only','--tmpfs','/tmp:rw,exec,size=4g','--shm-size=1g']
    for host,guest,mode in mounts:cmd += ['-v',f'{host}:{guest}:{mode}']
    env = dict(PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME='/tmp/cache',HF_HOME='/tmp/hf',
        TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
        TORCHINDUCTOR_CACHE_DIR='/tmp/inductor',TRITON_CACHE_DIR='/tmp/triton',TORCH_LOGS='recompiles',
        TORCH_HOME='/tmp/torch',MPLCONFIGDIR='/tmp/matplotlib',
        PYTHONPATH='/opt/OverDrive_src/scripts/streaming:/opt/OverDrive_src/research/feature_urgency/inference_overlap:/opt/OverDrive_src:/opt/MindDrive:/opt/Bench2Drive/leaderboard:/opt/Bench2Drive/scenario_runner:/opt/carla_pythonapi')
    for key,value in env.items():cmd += ['-e',key+'='+value]
    cmd += ['-w','/opt/MindDrive','overdrive-minddrive-closedloop:20261020-deps',
        '/opt/conda/envs/md/bin/python','/opt/OverDrive_src/scripts/streaming/minddrive_service_pair.py',
        '--capture','/results/'+capture,'--out','/results/'+name,'--matrix-compile',kind,'--order-seed',str(seed)]
    return cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name',required=True)
    p.add_argument('--part',choices=['minddrive','impromptu','impromptu-overhead','impromptu-confirm'],required=True)
    a = p.parse_args()
    assert a.name.replace('_','').isalnum()
    campaign = RESULTS/a.name
    campaign.mkdir(exist_ok=False)
    source = snapshot(campaign/'source')
    jobs = []
    if a.part == 'minddrive':
        save(campaign/'container.json', json.loads(subprocess.check_output(['docker','image','inspect','overdrive-minddrive-closedloop:20261020-deps'],text=True)))
        for i,kind in enumerate(['autocast','half','half','autocast']):
            name = a.name+'_'+str(i)+'_'+kind
            jobs.append((name,minddrive_command(source,name,kind,2601+i),2400))
    else:
        choices = [(0,2,4),(8,2,4),(4,4,8),(16,2,4),(4,2,4),(16,4,8),(8,4,8),(16,2,4),(0,2,4)]
        if a.part=='impromptu-overhead':choices = [(0,2,4),(16,2,4)]
        if a.part=='impromptu-confirm':choices = [(16,4,8)]
        for i,(length,lo,hi) in enumerate(choices):
            name = a.name+'_'+str(i)
            cmd = [PYTHON,str(source/'scripts/streaming/impromptu_engine_probe.py'), '--out',str(RESULTS/name),
                '--mode','ngram' if length else 'native','--spec-tokens',str(length or 16),
                '--lookup-min',str(lo),'--lookup-max',str(hi),'--source-manifest',str(source/'source_manifest.json')]
            if a.part=='impromptu':cmd += ['--metrics']
            jobs.append((name,cmd,1200))
    save(campaign/'jobs.json',jobs)
    records = []
    for name,cmd,limit in jobs:
        if shutil.disk_usage(ROOT).free < 25*2**30:
            save(campaign/'stopped.json',dict(reason='disk reserve below 25GiB',next=name));break
        assert not (RESULTS/name).exists()
        started = time.time()
        print('START',name,flush=True)
        with (campaign/(name+'.log')).open('w') as log:
            env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',VLLM_USE_V1='1')
            if a.part!='minddrive':
                cache = campaign/(name+'_cache')
                env.update(VLLM_CACHE_ROOT=str(cache/'vllm'),
                           TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
                           TRITON_CACHE_DIR=str(cache/'triton'))
            try:
                r = subprocess.run(cmd,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=limit)
                code = r.returncode
            except subprocess.TimeoutExpired:
                code = 124
                if a.part=='minddrive':subprocess.run(['docker','stop','-t','10','overdrive-search-'+name],stdout=log,stderr=log)
                # Do not launch another GPU process after a timeout with uncertain cleanup.
        records.append(dict(name=name,returncode=code,started_epoch=started,wall_s=time.time()-started))
        if a.part!='minddrive':
            save(campaign/(name+'_cache_files.json'), {
                str(f.relative_to(cache)):hashlib.sha256(f.read_bytes()).hexdigest()
                for f in cache.rglob('*') if f.is_file()})
        save(campaign/'progress.json',records)
        print('END',name,code,records[-1]['wall_s'],flush=True)
        if code:break
    save(campaign/'finished.json',dict(completed=len(records),scheduled=len(jobs),all_ok=len(records)==len(jobs) and all(r['returncode']==0 for r in records)))


if __name__ == '__main__':main()
