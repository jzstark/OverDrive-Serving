"""Bounded follow-up: concurrent results, CPU preparation, cancellation, memory."""
import time
import random

import numpy as np
import torch

from experiment_utils import clone, compare, outputs, restore, save, state
from minddrive_pipeline import PendingVision, pair_run
from minddrive_stages import capture_groups, operation


def trace_pairs(out,model,prepared,histories):
    from minddrive_stages import measure_pair
    rows=[]
    with torch.inference_mode():
        captured=capture_groups(model,prepared,histories)
        streams=[torch.cuda.current_stream(),torch.cuda.Stream(),torch.cuda.Stream()]
        calls=[]
        for name in ['object_block','decision_block']:
            model.lm_head.set_adapter('decision_expert' if name=='decision_block' else 'action_expert')
            a,_=operation(captured[3]['vision_block']);b,_=operation(captured[2][name])
            for _ in range(5): measure_pair(a,b,'parallel',streams)
            calls.append((name,a,b))
        torch.cuda.cudart().cudaProfilerStart()
        for name,a,b in calls:
            model.lm_head.set_adapter('decision_expert' if name=='decision_block' else 'action_expert')
            def tagged(fn,label):
                def call():
                    with torch.cuda.nvtx.range(label): return fn()
                return call
            for mode in ['serial','parallel']:
                with torch.cuda.nvtx.range('PAIRGROUP|vision+'+name+'|'+mode):
                    row=measure_pair(tagged(a,'OP|vision_block'),tagged(b,'OP|'+name),mode,streams)
                rows.append(dict(pair=['vision_block',name],mode=mode,**row))
        torch.cuda.cudart().cudaProfilerStop()
    save(out/'pair_trace.json',rows)


def unwrap(value):
    if value.__class__.__name__ == 'DataContainer':
        return unwrap(value.data)
    if isinstance(value, dict):
        return {k: unwrap(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [unwrap(v) for v in value]
    return value


def verify(out,runtime,model,prepared,refs,histories):
    from adapters.minddrive.native import batch_for_index
    with torch.inference_mode():
        captures=capture_groups(model,prepared,histories)
        pairs=[('vision_block','vision_block'),('vision_mlp','vision_rope'),
               ('vision_block','map_block'),('vision_block','object_block'),
               ('vision_block','decision_block'),('vision_block','action_block')]
        checks=[]
        for an,bn in pairs:
            model.lm_head.set_adapter('decision_expert' if bn=='decision_block' else 'action_expert')
            for graph in [False,True]:
                a,ar=operation(captures[3][an]);b,br=operation(captures[2][bn])
                sa,sb=torch.cuda.Stream(),torch.cuda.Stream()
                graphs=[]
                if graph:
                    def capture(fn,stream):
                        with torch.cuda.stream(stream):
                            for _ in range(3): fn()
                        torch.cuda.synchronize()
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g,stream=stream): result=fn()
                        graphs.append((g,result))
                        def replay():
                            g.replay()
                            return result
                        return replay
                    a=capture(a,sa);b=capture(b,sb)
                torch.cuda.synchronize()
                with torch.cuda.stream(sa): ya=a()
                with torch.cuda.stream(sb): yb=b()
                torch.cuda.synchronize()
                row=dict(pair=[an,bn],cuda_graph=graph,a=compare(ar,ya),b=compare(br,yb))
                assert row['a']['exact'] and row['b']['exact'],row
                checks.append(row)
        save(out/'concurrent_outputs.json',checks)
        del captures,graphs,a,b,ya,yb

        # Input i+1 preparation can overlap the independent vision of input i.
        rows=[]
        reference_batches={}
        input_rng={}
        for i in range(3,8):
            input_rng[i]=(random.getstate(),np.random.get_state(),torch.get_rng_state())
            reference_batches[i]=unwrap(batch_for_index(runtime,i))
        for repeat in range(3):
            for index in range(2,7):
                reference_features=model.extract_feat(clone(prepared[index][1]['img']))
                for mode in (['serial','overlap'] if repeat%2==0 else ['overlap','serial']):
                    img=clone(prepared[index][1]['img'])
                    py_rng,np_rng,cpu_rng=input_rng[index+1]
                    def prepare_next():
                        # Eval GridMask consumes NumPy RNG before its no-op return.
                        # Keep the native prompt's random marker tied to its input.
                        random.setstate(py_rng);np.random.set_state(np_rng);torch.set_rng_state(cpu_rng)
                        return batch_for_index(runtime,index+1)
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    if mode=='serial':
                        batch=prepare_next()
                        features=model.extract_feat(img)
                    else:
                        features=model.extract_feat(img)
                        batch=prepare_next()
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter()-start)*1000
                    row=dict(mode=mode,repeat=repeat,vision_index=index,prepare_index=index+1,ms=elapsed,
                             vision_check=compare(reference_features,features),
                             batch_check=compare(reference_batches[index+1],unwrap(batch)))
                    assert row['vision_check']['exact'] and row['batch_check']['exact'],row
                    rows.append(row)
        save(out/'cpu_overlap.json',rows)
        del reference_batches,reference_features,features,batch

        restore(model,histories[1])
        before=state(model)
        pending=PendingVision(model,clone(prepared[3][1]['img']),torch.cuda.Stream())
        torch.cuda.synchronize()
        pending.advance(force=True)
        pending.advance(force=True)
        pending.event.synchronize()
        submitted=list(pending.submitted)
        pending.steps.close()  # No further vision blocks are submitted.
        unchanged=compare(before,state(model))
        metas,data=clone(prepared[2])
        result=model.simple_test(metas,**data)
        torch.cuda.synchronize()
        cancellation=dict(submitted=submitted,remaining_blocks_not_submitted=23,
                          state_before_current=unchanged,output=compare(refs[2],outputs(result)),
                          state_after_current=compare(histories[2],state(model)),
                          scope='abandon stateless future vision only; already submitted work waited')
        assert submitted==['prefix','block_0'] and unchanged['exact']
        assert cancellation['output']['exact'] and cancellation['state_after_current']['exact']
        save(out/'cancellation.json',cancellation)
        del pending,before,result,metas,data

        memory=[]
        for mode in ['serial','module','groups']:
            restore(model,histories[1])
            inputs=clone(prepared[2:4])
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            row,r0,r1,h0=pair_run(model,inputs,mode)
            row.update(mode=mode,baseline_allocated_bytes=base,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       output0=compare(refs[2],outputs(r0)),output1=compare(refs[3],outputs(r1)),
                       state0=compare(histories[2],h0),state1=compare(histories[3],state(model)))
            assert all(row[k]['exact'] for k in ('output0','output1','state0','state1'))
            memory.append(row)
            del inputs,row,r0,r1,h0
        save(out/'memory.json',memory)
        print('VERIFY complete',len(checks),'pairs',len(rows),'CPU samples',flush=True)
