"""Prepared-stage SM partition probe, with per-context Graph capture and state gates."""
import ctypes as C
import hashlib
import json
import time
from pathlib import Path
import torch
from weight_prefetch import Prefetch


def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,(tuple,list)):return [cpu(x) for x in value]
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    return value

def check(a,b):
    if isinstance(a,torch.Tensor):
        assert a.shape==b.shape and a.dtype==b.dtype
        finite=bool(torch.isfinite(b).all())
        return dict(exact=bool(torch.equal(a,b)),finite=finite,
                    max_abs=float((a.double()-b.double()).abs().max()) if a.numel() else 0.)
    if isinstance(a,(tuple,list,dict)):
        pairs=[(a[k],b[k]) for k in a] if isinstance(a,dict) else list(zip(a,b))
        assert len(a)==len(b)
        results=[check(x,y) for x,y in pairs]
        return dict(exact=all(x['exact'] for x in results),finite=all(x['finite'] for x in results),max_abs=max([x['max_abs'] for x in results]+[0.]))
    return dict(exact=a==b,finite=True,max_abs=0.)


def run(a_fn,b_fn,reset,state,out,bridge,sm_ptx,reverse=False,capture=(True,True),cleanup=None,warmups=2):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    lib=C.CDLL(str(bridge));lib.overlap_create.argtypes=[C.c_uint,C.POINTER(C.c_uint64)]
    marker=Prefetch(sm_ptx,kernel_name=b'record_sm')
    def mark(tensor):
        ptr=C.c_void_p(tensor.data_ptr());params=(C.c_void_p*1)(C.cast(C.byref(ptr),C.c_void_p))
        marker.check(marker.driver.cuLaunchKernel(marker.kernel,1024,1,1,128,1,1,0,C.c_void_p(torch.cuda.current_stream().cuda_stream),params,None))
    rows=[];builds=[];memberships=[];reference=None
    # Full-device reference always first; reverse only subsequent allocations.
    for split in ([0,32,64,96] if reverse else [0,96,64,32]):
        handles=(C.c_uint64*4)()
        if split:
            status=lib.overlap_create(split,handles);assert status==0,(split,status)
            streams=[torch.cuda.ExternalStream(handles[i]) for i in range(2)]
        else:streams=[torch.cuda.Stream(),torch.cuda.Stream()]
        graphs=[];outputs=[];start=time.monotonic()
        for fn,stream,do_capture in zip((a_fn,b_fn),streams,capture):
            for _ in range(warmups):
                reset();torch.cuda.synchronize()
                with torch.cuda.stream(stream):fn()
                stream.synchronize()
            reset();torch.cuda.synchronize();graph=None;value=None
            if do_capture:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):value=fn()
            graphs.append(graph);outputs.append(value)
        torch.cuda.synchronize()
        builds.append(dict(split=split,wall_s=time.monotonic()-start))
        # Markers captured in exactly the same contexts, separately from timed work.
        seen=[]
        for stream in streams:
            ids=torch.full((1024,),-1,device='cuda',dtype=torch.int32)
            stream.wait_stream(torch.cuda.current_stream());g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):mark(ids)
            with torch.cuda.stream(stream):g.replay()
            stream.synchronize();seen.append(sorted(set(ids.cpu().tolist())))
            del g,ids
        membership=dict(split=split,allocated=list(handles)[2:] if split else [128,128],observed=[len(x) for x in seen],sm_ids=seen,disjoint=not bool(set(seen[0])&set(seen[1])))
        memberships.append(membership);save(out/'membership.json',memberships)
        if split:assert membership['disjoint'] and membership['observed']==membership['allocated'],membership
        sa,sb=streams
        def launch(index):
            if graphs[index] is None:outputs[index]=(a_fn,b_fn)[index]()
            else:graphs[index].replay()
        for repeat in range(6):
            for mode in (('serial','parallel') if repeat%2==0 else ('parallel','serial')):
                reset();torch.cuda.synchronize()
                start,ae,be=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                start.record(sa);sb.wait_event(start)
                if mode=='parallel':
                    with torch.cuda.stream(sb):launch(1);be.record()
                with torch.cuda.stream(sa):launch(0);ae.record()
                if mode=='serial':
                    sb.wait_event(ae)
                    with torch.cuda.stream(sb):launch(1);be.record()
                torch.cuda.synchronize()
                result=dict(a=cpu(outputs[0]),b=cpu(outputs[1]),state=cpu(state()),rng=cpu(torch.cuda.get_rng_state()))
                if reference is None:reference=result
                checks={k:check(reference[k],v) for k,v in result.items()}
                rows.append(dict(split=membership['allocated'],mode=mode,repeat=repeat,a_ms=start.elapsed_time(ae),b_finish_ms=start.elapsed_time(be),pair_ms=max(start.elapsed_time(ae),start.elapsed_time(be)),checks=checks))
                save(out/'rows.json',rows)
                assert all(x['finite'] for x in checks.values()),checks
        # Destroy graphs and their output owners before destroying green contexts.
        del graphs,outputs,graph,value,stream,sa,sb,streams
        torch.cuda.synchronize()
        if cleanup is not None:cleanup()
        if split:assert lib.overlap_destroy()==0
        torch.cuda.empty_cache()
    save(out/'builds.json',builds)
    save(out/'complete.json',dict(rows=len(rows),bridge_sha256=hashlib.sha256(Path(bridge).read_bytes()).hexdigest(),sm_ptx_sha256=hashlib.sha256(Path(sm_ptx).read_bytes()).hexdigest(),peak_bytes=torch.cuda.max_memory_allocated(),scope='prepared stage pair; not end-to-end or continuous-stream freshness'))
