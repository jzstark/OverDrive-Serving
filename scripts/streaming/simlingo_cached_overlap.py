"""C: next-frame native vision versus cached SimLingo language, ordered full frames."""
import random
import time
import torch
from experiment_utils import clone,compare,save
import simlingo_fixed_modules as fixed


def run(model,examples,bank,greedy,encoder,extract,pixels,vp,stream,refs,out,repeats):
    encoder.extract_feature=extract
    side=torch.cuda.Stream()
    vision=fixed.VisionGraphs(encoder,pixels,side)
    cases=['serial_full','full_decode','prefix1_decode','prefix2_decode']
    def trial(case,period):
        pending=None;rows=[];outputs=[];current=None
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        begin_wall=time.perf_counter()
        with torch.cuda.stream(stream):
            anchor=torch.cuda.Event(enable_timing=True);anchor.record()
            def generated(*args,**kwargs):
                bank.reset();value=greedy(*args,**kwargs);bank.generation=False
                return value
            model.language_model.greedy_sample=generated
            for i,ex in enumerate(examples):
                delay=period*i/1000-(time.perf_counter()-begin_wall)
                if delay>0:time.sleep(delay)
                start=torch.cuda.Event(enable_timing=True);start.record()
                frame_begin=start if pending is None else pending[0]
                if pending is None:
                    pixels.copy_(ex.camera_images.reshape(pixels.shape));vp['graph'].replay();current=vp['output']
                else:
                    first,last,done=pending
                    with torch.cuda.stream(side):
                        side.wait_event(previous_end)
                        for part in vision.parts[done:]:part['graph'].replay()
                        last.record()
                    stream.wait_event(last)
                    current=vision.full['output'] if done==len(vision.parts) else vision.parts[-1]['output']
                current=current.clone();consumed=torch.cuda.Event();consumed.record()
                encoder.extract_feature=lambda x:current
                pending=None
                lang_start,finish=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                def offered(embeddings,*args,**kwargs):
                    nonlocal pending
                    eligible=(case!='serial_full' and i+1<len(examples) and bank.generation and bank.seen>0
                              and pending is None and (time.perf_counter()-begin_wall)*1000 >= (i+1)*period)
                    if eligible:
                        gate=torch.cuda.Event();gate.record()
                        with torch.cuda.stream(side):
                            side.wait_event(consumed);side.wait_event(gate)
                            first,last=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                            first.record();vision.input.copy_(examples[i+1].camera_images.reshape(vision.input.shape))
                            if case=='full_decode':
                                vision.full['graph'].replay();done=len(vision.parts)
                            else:
                                done=int(case[6])
                                for part in vision.parts[:done]:part['graph'].replay()
                        pending=(first,last,done)
                    return bank(embeddings,*args,**kwargs)
                model.language_model.forward=offered
                lang_start.record();value=model(ex);finish.record();finish.synchronize()
                previous_end=finish
                rows.append(dict(index=i,language_ms=lang_start.elapsed_time(finish),service_ms=frame_begin.elapsed_time(finish),dispatch_service_ms=start.elapsed_time(finish),
                    completion_ms=(time.perf_counter()-begin_wall)*1000,response_ms=(time.perf_counter()-begin_wall)*1000-i*period,
                    early_units=0 if pending is None else pending[2],gpu_end_ms=anchor.elapsed_time(finish),allocated=torch.cuda.memory_allocated()))
                outputs.append(value)
            wall=(time.perf_counter()-begin_wall)*1000
        checks=[compare(x,clone(y,'cpu')) for x,y in zip(refs,outputs)]
        assert all(c['exact'] and c['finite'] for c in checks),(case,checks)
        return dict(case=case,period_ms=period,total_ms=wall,gpu_span_ms=rows[-1]['gpu_end_ms'],frames=rows,checks=checks,
                    peak_allocated=torch.cuda.max_memory_allocated())
    for case in cases:trial(case,0)
    rng=random.Random(1919);rows=[]
    for rep in range(repeats):
        for period in [0,50]:
            order=list(cases);rng.shuffle(order)
            for case in order:
                row=trial(case,period);row['repeat']=rep;rows.append(row)
            save(out/'overlap_timings.json',rows)
        print('SIM_OVERLAP',rep,[(r['case'],round(r['gpu_span_ms'],2)) for r in rows[-len(cases):]],flush=True)
    encoder.extract_feature=extract
    save(out/'overlap_complete.json',dict(streams=len(rows),frames=len(examples),precision='native BF16 + FP32 LoRA; cached language, original full action',
        scope='GPU-ready declared arrivals, no CPU preparation/H2D; own output exact checks; first-frame GPU-ready service excludes prep'))
