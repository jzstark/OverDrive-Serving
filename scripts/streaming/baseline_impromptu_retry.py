"""Run the final logging repair if the shared repair budget still permits it."""
import json
import os
from pathlib import Path
import time
from run_structure_cpu import ROOT,save,sha
from toolbox_supervisor import run

BASE=ROOT/'runs/streaming/baseline_remaining_20261111'
SIM=ROOT/'runs/streaming/baseline_simlingo_retry_20261111'
MD=ROOT/'runs/streaming/baseline_minddrive_retry_v2_20261111'
RUN=ROOT/'runs/streaming/baseline_impromptu_retry_v2_20261111'
OUT=ROOT/'findings/streaming/baseline_impromptu_retry_v2_20261111'


def main():
    RUN.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
    wrapper=ROOT/'scripts/streaming/baseline_impromptu_retry_worker.py'
    protocol=ROOT/'findings/streaming/baseline_b3_retry_v2_protocol_20261111.md'
    manifest=json.loads((BASE/'frozen.json').read_text())
    save(RUN/'frozen.json',dict(source_manifest=sha(BASE/'frozen.json'),wrapper_sha256=sha(wrapper),
        protocol_sha256=sha(protocol),controller_sha256=sha(Path(__file__))))
    until=time.monotonic()+18000
    while not (MD/'complete.json').exists():
        if time.monotonic()>until:raise RuntimeError('previous queues failed to terminate')
        save(RUN/'active.json',dict(status='waiting_for_minddrive_retry',heartbeat_epoch=time.time()))
        time.sleep(2)
    prior=json.loads((BASE/'complete.json').read_text())
    sim=json.loads((SIM/'complete.json').read_text());md=json.loads((MD/'complete.json').read_text())
    repair_used=sim['wall_s']+md['wall_s'];began=time.monotonic()
    original_imp=sum(r['wall_s'] for r in prior['runs'] if r['model']=='impromptu')
    allowance=min(5400-original_imp,21600-prior['wall_s']-prior['b1_wall_s']-repair_used)
    deadline=began+allowance;result=dict(status='running',runs=[],errors={},budget_s=allowance)
    variants=['native_serial','optimized_serial','optimized_pipe']
    try:
        for block in range(5):
            for variant in variants[block%3:]+variants[:block%3]:
                if time.monotonic()+600>deadline:raise RuntimeError('insufficient registered repair budget for next process')
                for p in ['baseline_impromptu_worker.py','baseline_impromptu_prepare.py','baseline_preparation.py']:
                    assert sha(ROOT/'scripts/streaming'/p)==manifest['sources']['scripts/streaming/'+p]
                name=f'impromptu_{block}_{variant}';folder=RUN/name
                env=dict(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                    TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT),MPLCONFIGDIR=str(RUN/'mpl'),
                    TRITON_CACHE_DIR=str(RUN/(name+'_cache')/'triton'),
                    TORCHINDUCTOR_CACHE_DIR=str(RUN/(name+'_cache')/'inductor'),
                    VLLM_CACHE_ROOT=str(RUN/(name+'_cache')/'vllm'))
                command=['/home/stark/Tools/anaconda3/envs/impromptu-vllm/bin/python',str(wrapper),
                    '--out',str(folder),'--variant',variant]
                save(RUN/'active.json',dict(name=name,started_epoch=time.time()))
                supervisor=RUN/(name+'_supervisor')
                run([dict(name=name,command=command,cwd=str(ROOT),env=env,timeout_s=600)],supervisor,deadline-time.monotonic())
                execution=json.loads((supervisor/'finished.json').read_text())['records'][0]
                r=dict(model='impromptu',block=block,prompt='',variant=variant,**execution)
                path=folder/'result.json'
                if path.exists():r.update(path=str(path),result=json.loads(path.read_text()),result_sha256=sha(path))
                result['runs'].append(r);save(OUT/'results.json',result)
                print('IMPROMPTU_RETRY',name,execution['status'],flush=True)
                if execution['status']!='ok':raise RuntimeError(f'{name} failed')
        result['status']='complete'
    except Exception as error:
        result.update(status='stopped',errors=dict(impromptu=repr(error)))
    result['wall_s']=time.monotonic()-began
    save(OUT/'results.json',result);save(RUN/'complete.json',result)
    (RUN/'active.json').unlink(missing_ok=True)


if __name__=='__main__':main()
