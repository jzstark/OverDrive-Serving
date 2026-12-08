"""One bounded compiler-wiring retry after the independent model queue ends."""
import json
import os
from pathlib import Path
import time
from run_structure_cpu import ROOT,save,sha
from toolbox_supervisor import run

BASE=ROOT/'runs/streaming/baseline_remaining_20261111'
RUN=ROOT/'runs/streaming/baseline_simlingo_retry_20261111'
OUT=ROOT/'findings/streaming/baseline_simlingo_retry_20261111'


def main():
    RUN.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
    source=BASE/'source'
    manifest=json.loads((BASE/'frozen.json').read_text())
    for p,digest in manifest['sources'].items():assert sha(source/p)==digest,p
    protocol=ROOT/'findings/streaming/baseline_b2_simlingo_retry_protocol_20261111.md'
    save(RUN/'frozen.json',dict(source_manifest=sha(BASE/'frozen.json'),protocol_sha256=sha(protocol),
        controller_sha256=sha(Path(__file__)),CC='/usr/bin/gcc',CXX='/usr/bin/g++'))
    end=time.monotonic()+14000
    while not (BASE/'complete.json').exists():
        if time.monotonic()>end:raise RuntimeError('original queue failed to terminate')
        save(RUN/'active.json',dict(status='waiting_for_original_queue',heartbeat_epoch=time.time()))
        time.sleep(2)
    prior=json.loads((BASE/'complete.json').read_text())
    prior_sim=sum(r['wall_s'] for r in prior['runs'] if r['model']=='simlingo')
    started=time.monotonic()
    deadline=started+min(3600-prior_sim,21600-prior['wall_s']-prior['b1_wall_s'])
    result=dict(status='running',runs=[],errors={},prior_simlingo_s=prior_sim)
    variants=['native_serial','optimized_serial','optimized_pipe']
    env=dict(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',CC='/usr/bin/gcc',CXX='/usr/bin/g++',
        PYTHONPATH=os.pathsep.join([str(source),str(source/'harness/sdk'),str(source/'harness/core'),
            str(source/'scripts/streaming'),'/home/stark/Code/overdrive_upstream/simlingo',
            '/home/stark/Code/overdrive_upstream/simlingo/leaderboard',
            '/home/stark/Code/overdrive_upstream/simlingo/scenario_runner','/home/stark/software/carla0915/PythonAPI/carla']),
        MPLCONFIGDIR=str(RUN/'mpl'))
    try:
        for block in range(5):
            for prompt in ['description','direct']:
                for variant in variants[block%3:]+variants[:block%3]:
                    name=f'simlingo_{block}_{prompt}_{variant}'
                    if time.monotonic()+30>deadline:raise RuntimeError('registered budget exhausted')
                    folder=RUN/name
                    # Worker derives ROOT from its location; datasets stay in the real workspace.
                    worker=ROOT/'scripts/streaming/baseline_simlingo_worker.py'
                    assert sha(worker)==manifest['sources']['scripts/streaming/baseline_simlingo_worker.py']
                    for p,digest in manifest['sources'].items():
                        if p.startswith(('adapters/simlingo/','scripts/streaming/')):
                            assert sha(ROOT/p)==digest,p
                    env['TRITON_CACHE_DIR']=str(RUN/(name+'_cache'))
                    command=['/home/stark/Tools/anaconda3/envs/simlingo/bin/python',str(worker),
                        '--out',str(folder),'--variant',variant,'--prompt',prompt]
                    save(RUN/'active.json',dict(name=name,started_epoch=time.time()))
                    supervisor=RUN/(name+'_supervisor')
                    run([dict(name=name,command=command,cwd=str(ROOT),env=env,timeout_s=300)],supervisor,deadline-time.monotonic())
                    execution=json.loads((supervisor/'finished.json').read_text())['records'][0]
                    r=dict(model='simlingo',block=block,prompt=prompt,variant=variant,**execution)
                    path=folder/'result.json'
                    if path.exists():r.update(path=str(path),result=json.loads(path.read_text()),result_sha256=sha(path))
                    result['runs'].append(r);save(OUT/'results.json',result)
                    print('SIMLINGO_RETRY',name,execution['status'],flush=True)
                    if execution['status']!='ok':raise RuntimeError(f'{name} failed')
        result['status']='complete'
    except Exception as error:
        result.update(status='stopped',errors=dict(simlingo=repr(error)))
    result['wall_s']=time.monotonic()-started
    save(OUT/'results.json',result);save(RUN/'complete.json',result)
    (RUN/'active.json').unlink(missing_ok=True)


if __name__=='__main__':main()
