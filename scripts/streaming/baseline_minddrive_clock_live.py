"""Complete the authorized MD comparison with one clock and the original budget."""
import json
from pathlib import Path
import shutil
import time
from run_structure_cpu import ROOT,save,sha
from search_space_batch import minddrive_command
from toolbox_supervisor import run
from analyze_baseline_delivery import flow_metrics

BASE=ROOT/'runs/streaming/baseline_remaining_20261111'
SIM=ROOT/'runs/streaming/baseline_simlingo_retry_20261111'
MD=ROOT/'runs/streaming/baseline_minddrive_retry_v2_20261111'
IMP=ROOT/'runs/streaming/baseline_impromptu_retry_v2_20261111'
RUN=ROOT/'runs/streaming/baseline_minddrive_clock_20261111'
OUT=ROOT/'findings/streaming/baseline_minddrive_clock_20261111'


def main():
    RUN.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
    source=RUN/'source';shutil.copytree(BASE/'source',source)
    wrappers=['baseline_minddrive_retry_worker.py','baseline_minddrive_clock_worker.py']
    for name in wrappers:shutil.copy2(ROOT/'scripts/streaming'/name,source/'scripts/streaming'/name)
    protocol=ROOT/'findings/streaming/baseline_b2_minddrive_clock_protocol_20261111.md'
    save(RUN/'frozen.json',dict(source_manifest=sha(BASE/'frozen.json'),
        wrappers={name:sha(source/'scripts/streaming'/name) for name in wrappers},
        protocol_sha256=sha(protocol),controller_sha256=sha(Path(__file__))))
    until=time.monotonic()+7000
    while not (IMP/'complete.json').exists():
        if time.monotonic()>until:raise RuntimeError('preceding queue did not terminate')
        save(RUN/'active.json',dict(status='waiting_for_impromptu',heartbeat_epoch=time.time()))
        time.sleep(2)
    prior=json.loads((BASE/'complete.json').read_text())
    sim=json.loads((SIM/'complete.json').read_text());md=json.loads((MD/'complete.json').read_text())
    imp=json.loads((IMP/'complete.json').read_text())
    md_used=md['wall_s']+sum(r['wall_s'] for r in prior['runs'] if r['model']=='minddrive')
    used=prior['wall_s']+prior['b1_wall_s']+sim['wall_s']+md['wall_s']+imp['wall_s']
    began=time.monotonic();allowance=min(3600-md_used,21600-used);deadline=began+allowance
    result=dict(status='running',runs=[],errors={},budget_s=allowance,prior_minddrive_s=md_used)
    variants=['native_serial','optimized_serial','optimized_pipe']
    try:
        for block in range(5):
            for variant in variants[block%3:]+variants[:block%3]:
                if time.monotonic()+600>deadline:raise RuntimeError('insufficient model budget for next process')
                name=f'minddrive_{block}_{variant}'
                command=minddrive_command(source,'baseline_clock_'+name,'half',2701)
                command=[s.replace('minddrive_service_capture_v1','minddrive_20hz_capture_v1') for s in command]
                pos=command.index('/opt/OverDrive_src/scripts/streaming/minddrive_service_pair.py')
                command=command[:pos]+['/opt/OverDrive_src/scripts/streaming/baseline_minddrive_clock_worker.py',
                    '--capture','/results/minddrive_20hz_capture_v1','--out',
                    '/results/baseline_minddrive_clock_20261111/'+name,'--frames','64','--variant',variant]
                save(RUN/'active.json',dict(name=name,started_epoch=time.time()))
                supervisor=RUN/(name+'_supervisor')
                run([dict(name=name,command=command,cwd=str(ROOT),timeout_s=600,
                    container='overdrive-search-baseline_clock_'+name)],supervisor,deadline-time.monotonic())
                execution=json.loads((supervisor/'finished.json').read_text())['records'][0]
                r=dict(model='minddrive',block=block,prompt='',variant=variant,**execution)
                path=RUN/name/'result.json'
                if path.exists():r.update(path=str(path),result=json.loads(path.read_text()),result_sha256=sha(path))
                result['runs'].append(r);save(OUT/'results.json',result)
                print('MINDDRIVE_CLOCK',name,execution['status'],flush=True)
                if execution['status']!='ok':raise RuntimeError(f'{name} failed')
                summary=r['result'];rows=json.loads((path.parent/'stream.json').read_text())['rows']
                measured=flow_metrics(rows,100000000,summary['count'],[int(b) for b in summary['budgets']])
                for b,v in measured['coverage'].items():assert abs(v-summary['budgets'][b])<1e-10
        result['status']='complete'
    except Exception as error:
        result.update(status='stopped',errors=dict(minddrive=repr(error)))
    result['wall_s']=time.monotonic()-began
    save(OUT/'results.json',result);save(RUN/'complete.json',result)
    (RUN/'active.json').unlink(missing_ok=True)


if __name__=='__main__':main()
