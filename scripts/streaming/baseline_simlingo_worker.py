"""Current deployed SimLingo: native, optimized synchronous, optimized pipeline."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'harness/sdk'),str(ROOT/'harness/core')]
from adapters.simlingo.streaming import StreamingAdapter,fingerprint
from baseline_preparation import prepared_inputs
from flashdrive_phase_stream import coverage


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variant',choices=['native_serial','optimized_serial','optimized_pipe'],required=True)
    p.add_argument('--prompt',choices=['description','direct'],required=True);a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    import torch
    source=ROOT/'research/feature_urgency/artifacts/event_probe_v2/capture/town05_v2_03_normal/frames.json'
    selected=json.loads(source.read_text())[:64]
    for row in selected:row['image']=str(source.parent/row['image'])
    local_frames=a.out/'frames.json';local_frames.write_text(json.dumps(selected))
    adapter=StreamingAdapter()
    mode='native' if a.variant=='native_serial' else ('no_kv_graph' if a.prompt=='description' else 'kv_graph')
    adapter.setup(dict(out_dir=str(a.out),mode=mode,prompt_mode=a.prompt,execution_context='deployment',
        cpu_policy='selected_then_prepare',frames_path=str(local_frames)))
    indices=list(range(min(64,len(adapter.rows))))
    period=50000000;origin=time.monotonic_ns()+50000000;preps=[];rows=[];values=[]
    def prepare(i):return adapter.build(adapter.rows[i],adapter.path.parent,adapter.tokenizer)
    feed=prepared_inputs(indices,period,origin,prepare,a.variant=='optimized_pipe',preps,torch.inference_mode)
    try:
        with torch.inference_mode():
            for cpu,prep,_ in feed:
                t=time.monotonic_ns();i=prep['index']
                cpu=adapter.tree(cpu,lambda x:x.pin_memory())
                item=adapter.tree(cpu,lambda x:x.cuda(non_blocking=True));torch.cuda.synchronize()
                output=adapter.serialize(adapter.predict(item));done=time.monotonic_ns()
                exact=fingerprint(output)==adapter.references[i]
                calls=adapter.counter.snapshot();assert exact and calls==adapter.reference_calls[i],i
                rows.append(dict(**prep,model_start_ns=t-origin,publish_ns=done-origin,service_ns=done-t,generated=True))
                values.append(dict(index=i,output=output,exact=exact,calls=calls));adapter.outputs+=1
        summary=dict(variant=a.variant,prompt=a.prompt,mode=mode,count=len(indices),period_ms=50,
            qualified=True,drain_ms=rows[-1]['publish_ns']/1e6,
            budgets={str(b):coverage(rows,period,len(indices),b*1000000) for b in (100,200,400,500,1000)},
            scope='Recorded JPEG frame ready through CPU-readable trajectory and description; all offered frames processed')
        (a.out/'result.json').write_text(json.dumps(dict(summary=summary,rows=rows,outputs=values,preparations=preps),indent=2)+'\n')
    finally:
        feed.close();adapter.teardown()
    print('SIMLINGO_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':main()
