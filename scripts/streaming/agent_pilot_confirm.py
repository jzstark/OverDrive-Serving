"""Independent confirmation of already-selected pilot candidates; no reselection."""
import argparse
import json
from pathlib import Path
from agent_pilot_sandbox import run
from agent_pilot_loop import compare,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True);p.add_argument('--ordinary',type=Path,required=True);p.add_argument('--overdrive',type=Path,required=True);p.add_argument('--requests',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    task=json.loads(a.task.read_text());out=a.out.resolve();out.mkdir();source=Path(task['source']).resolve()
    variants=[('native',source/'program.py')]
    for label,path in [('ordinary',a.ordinary),('overdrive',a.overdrive)]:
        choice=json.loads((path/'complete.json').read_text())['selected']['candidate']
        variants.append((label,source/'program.py' if choice=='native' else Path(choice)/'program.py'))
    save(out/'launch.json',dict(variants=[(k,str(v)) for k,v in variants],requests=str(a.requests),selection_frozen=True))
    results=[];reference=None
    for label,program in variants:
        target=out/label;target.mkdir();cfg=dict(task['evaluation']);argv=cfg.pop('command');timeout=cfg.pop('timeout')
        mounts=[m for m in cfg['mounts'] if m[1] not in ('/work','/work/program.py')]
        if a.requests:
            mounts=[m for m in mounts if m[1]!='/requests.json'];mounts.append([str(a.requests.resolve()),'/requests.json',False])
        cfg['mounts']=[[str(source),'/work',False],[str(program.resolve()),'/work/program.py',False]]+mounts+[[str(target),'/out',True]]
        execution=run(argv,log=target/'worker.log',timeout=timeout,**cfg);save(target/'execution.json',execution)
        if execution['returncode']:raise RuntimeError('confirmation failed: '+label)
        data=json.loads((target/'records.json').read_text())
        if reference is None:reference=data
        feedback=compare(reference,data);save(target/'feedback.json',feedback);results.append(dict(label=label,**feedback,execution=execution))
        print(label,feedback['exact'],feedback['mean_ms'],flush=True)
    save(out/'complete.json',dict(results=results,all_exact=all(r['exact'] for r in results),scope='independent pilot confirmation; no new candidate selection'))


if __name__=='__main__':main()
