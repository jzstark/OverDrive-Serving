import json, subprocess, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
prior=root/'runs/streaming/layer_precision_profile_20261112/rest_supervisor'
out=root/'runs/streaming/search_medium_20261112'
start=time.monotonic()
while True:
    ready=(prior.parent/'gpu_released.json').exists() and (prior/'finished.json').exists() and not (prior/'active.json').exists()
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True)
    if gpu.returncode:
        (out/'wait_stopped.json').write_text(json.dumps(dict(reason='nvidia-smi failed',stderr=gpu.stderr)))
        raise SystemExit(1)
    (out/'waiting.json').write_text(json.dumps(dict(heartbeat_epoch=time.time(),prior_finished=ready,compute_processes=gpu.stdout.strip())))
    if ready and not gpu.stdout.strip():break
    if time.monotonic()-start>14400:
        (out/'wait_stopped.json').write_text(json.dumps(dict(reason='prior run did not release GPU within four hours')))
        raise SystemExit(1)
    time.sleep(5)
(out/'waiting.json').unlink()
print('GPU_RELEASED_START_E1',flush=True)
stages=[('table',[sys.executable,str(root/'scripts/streaming/medium_search_supervisor.py'),'--root',str(out),'--out',str(out/'supervisor')]),
        ('replay',['/tmp/overdrive-search-venv/bin/python',str(root/'scripts/streaming/medium_search_replay.py'),'--root',str(out),'--out',str(out/'replay')]),
        ('confirmation',[sys.executable,str(root/'scripts/streaming/medium_search_confirm.py'),'--root',str(out)]),
        ('report',[sys.executable,str(root/'scripts/streaming/medium_search_report.py'),'--root',str(out),'--out',str(root/'findings/streaming/medium_search_20261112')])]
(out/'pipeline_jobs.json').write_text(json.dumps(stages,indent=2))
results=[]
for phase,command in stages:
    started=time.time()
    print('PHASE_START',phase,flush=True)
    code=subprocess.call(command,cwd=root)
    results.append(dict(phase=phase,returncode=code,started_epoch=started,elapsed_s=time.time()-started))
    (out/'pipeline_progress.json').write_text(json.dumps(results,indent=2))
    print('PHASE_END',phase,code,flush=True)
    if code:break
(out/'pipeline_finished.json').write_text(json.dumps(dict(stages=results,all_ok=len(results)==4 and all(r['returncode']==0 for r in results)),indent=2))
if results[-1]['returncode']:
    report=root/'findings/streaming/medium_search_20261112'
    (report/'execution_stop.json').write_text(json.dumps(dict(stages=results,run=str(out)),indent=2))
    (report/'report.md').write_text('# E1 execution stopped\n\nStage '+results[-1]['phase']+' exited with code '+str(results[-1]['returncode'])+'. Progress, paid costs, and stop details are saved under `'+str(out)+'`.\n')
raise SystemExit(results[-1]['returncode'])
