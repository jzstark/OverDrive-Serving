"""Directional interference measurements with explicit start/end dependencies."""
import argparse
import ctypes
import gc
import json
from pathlib import Path
import statistics

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from experiment_utils import compare, save, sha256, tensors
from ordered_overlap import GraphMarker
from priority_graph import captured_handle
from resource_probe import Cases, capture_simlingo, capture_minddrive

HERE=Path(__file__).resolve().parent


class RetainOutputs(TorchDispatchMode):
    def __init__(self):super().__init__();self.values=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        value=func(*args,**(kwargs or {}));self.values.append(value);return value


def opaque(fn,*args,**kwargs):
    # Legacy FlashAttention's pybind extension is incompatible with dispatch
    # instrumentation on inference tensors; preserve its native opaque call.
    with _disable_current_modes():return fn(*args,**kwargs)


class NativeChild:
    """Deterministic eval-only child graph; bypass PyTorch's nested RNG prologue."""
    def __init__(self,fn,stream):
        with torch.cuda.stream(stream):
            for _ in range(3):fn()
        torch.cuda.synchronize()
        self.owner=torch.cuda.CUDAGraph();self.owner.enable_debug_mode()
        with torch.cuda.graph(self.owner,stream=stream):
            self.value=fn();raw=captured_handle(stream)
        self.raw=raw
        self.driver=ctypes.CDLL('libcuda.so.1');self.executable=ctypes.c_void_p()
        assert self.driver.cuGraphInstantiateWithFlags(ctypes.byref(self.executable),raw,ctypes.c_uint64(0))==0
    def __call__(self):
        stream=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if torch.cuda.is_current_stream_capturing():
            status,ident,graph,count=ctypes.c_int(),ctypes.c_uint64(),ctypes.c_void_p(),ctypes.c_size_t()
            deps=ctypes.POINTER(ctypes.c_void_p)();node=ctypes.c_void_p()
            assert self.driver.cuStreamGetCaptureInfo_v2(stream,ctypes.byref(status),ctypes.byref(ident),ctypes.byref(graph),ctypes.byref(deps),ctypes.byref(count))==0
            assert self.driver.cuGraphAddChildGraphNode(ctypes.byref(node),graph,deps,count,self.raw)==0
            assert self.driver.cuStreamUpdateCaptureDependencies(stream,ctypes.byref(node),ctypes.c_size_t(1),ctypes.c_uint(1))==0
        else:
            assert self.driver.cuGraphLaunch(self.executable,stream)==0
        return self.value
    def __del__(self):
        if hasattr(self,'executable') and self.executable.value:self.driver.cuGraphExecDestroy(self.executable)


class Marker(GraphMarker):
    def record(self,stream):
        status,ident,graph,count=ctypes.c_int(),ctypes.c_uint64(),ctypes.c_void_p(),ctypes.c_size_t()
        deps=ctypes.POINTER(ctypes.c_void_p)()
        assert self.driver.cuStreamGetCaptureInfo_v2(ctypes.c_void_p(stream.cuda_stream),ctypes.byref(status),ctypes.byref(ident),ctypes.byref(graph),ctypes.byref(deps),ctypes.byref(count))==0
        assert status.value==1
        node=ctypes.c_void_p()
        assert self.driver.cuGraphAddEventRecordNode(ctypes.byref(node),graph,deps,count,self.event)==0
        assert self.driver.cuStreamUpdateCaptureDependencies(ctypes.c_void_p(stream.cuda_stream),ctypes.byref(node),ctypes.c_size_t(1),ctypes.c_uint(1))==0


def graph_pair(a,b,sa,sb,mode,cycles=0):
    # Initialize each stream's library workspace outside capture. Otherwise a later
    # graph can retain a cuBLAS workspace first allocated in another graph's pool.
    with torch.cuda.stream(sa):
        for _ in range(3):a()
    with torch.cuda.stream(sb):
        for _ in range(3):b()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph(); marks={k:Marker() for k in ['a_start','a_end','b_start','b_end']}
    events=[torch.cuda.Event() for _ in range(3)]; values={}
    retained=RetainOutputs()
    with torch.cuda.graph(graph,stream=sa),retained:
        events[0].record(sa);sb.wait_event(events[0])
        if mode!='b_only':
            marks['a_start'].record(sa);values['A']=a();marks['a_end'].record(sa)
        if mode=='serial':
            events[1].record(sa);sb.wait_event(events[1])
        with torch.cuda.stream(sb):
            if cycles and mode in ['parallel','delay_only']:torch.cuda._sleep(cycles)
            if mode!='a_only':
                marks['b_start'].record(sb)
                if mode!='delay_only':values['B']=b()
                marks['b_end'].record(sb)
            events[2].record(sb)
        sa.wait_event(events[2])
    return graph,marks,values,(events,retained,a,b)


def measure(pack):
    graph,marks,values,_=pack
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize();start.record();graph.replay();end.record();end.synchronize()
    row={'total_ms':start.elapsed_time(end)}
    for key,m in marks.items():
        if key.startswith('a_') and 'A' in values or key.startswith('b_') and 'B' in values:
            row[key+'_ms']=m.elapsed_from(start)
    return row


def verify(pack,refs):
    for value in pack[2].values():
        for tensor in tensors(value).values():
            if tensor.is_floating_point():tensor.fill_(float('nan'))
    pack[0].replay();torch.cuda.synchronize()
    checks={k:compare(refs[k],v) for k,v in pack[2].items()}
    assert all(c['exact'] and c['finite'] for c in checks.values()),checks
    return checks


def delay_scale(stream):
    samples=[]
    for _ in range(7):
        s,e=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        with torch.cuda.stream(stream):s.record();torch.cuda._sleep(1000000);e.record()
        e.synchronize();samples.append(s.elapsed_time(e))
    return 1000000/statistics.median(samples)


def main():
    p=argparse.ArgumentParser();p.add_argument('workload',choices=['simlingo','minddrive'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=31)
    p.add_argument('--self-test',action='store_true');p.add_argument('--only',nargs='+')
    p.add_argument('--trace',action='store_true')
    p.add_argument('--exclusive',action='store_true')
    p.add_argument('--caps',type=int,nargs='+',default=[0,16,32])
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    for name in ['protection_probe.py','resource_probe.py','ordered_overlap.py','priority_graph.py','experiment_utils.py']:
        (args.out/name).write_bytes((HERE/name).read_bytes())
    torch.set_num_threads(2);torch.manual_seed(0)
    with torch.inference_mode():
        cases=Cases()
        if args.self_test:
            x=torch.full((546,4864),.02,device='cuda',dtype=torch.bfloat16)
            w=torch.full((896,4864),.01,device='cuda',dtype=torch.bfloat16)
            n=torch.full((546,896),.03,device='cuda',dtype=torch.bfloat16)
            linear=lambda:torch.nn.functional.linear(x,w)
            norm=lambda:n*n.float().pow(2).mean(-1,keepdim=True).add(1e-6).rsqrt().to(n.dtype)
            cases.items={'mul':dict(call=linear,reference=linear()),'add':dict(call=norm,reference=norm())}
            owner=None;pairs=[('mul','add')]
        else:
            owner=globals()['capture_'+args.workload](args.out,cases)
            pairs=([('early_ffn_down',x) for x in ['early_norm','early_attention_core','last_token_logits']]
                   if args.workload=='simlingo' else [('vision_w3','vision_rope_window')])
            pairs += [(b,a) for a,b in list(pairs)]
        save(args.out/'cases.json',{k:v.get('metadata',{}) for k,v in cases.items.items()})
        lib=ctypes.CDLL(str(HERE/'artifacts/green_context_bridge.so'))
        lib.overlap_create.argtypes=[ctypes.c_uint,ctypes.POINTER(ctypes.c_uint64)]
        all_rows=[];checks={};scales=[]
        for an,bn in pairs:
            pair=an+'__'+bn
            if args.only and pair not in args.only:continue
            a,b=cases.items[an]['call'],cases.items[bn]['call']
            original_a,original_b=a,b
            refs={'A':cases.items[an]['reference'],'B':cases.items[bn]['reference']}
            sa,sb=torch.cuda.Stream(priority=-1),torch.cuda.Stream(priority=0)
            # Separate child graphs own each operator's private allocation pool.
            # Parent graphs contain only child launches, dependencies and markers.
            a,b=NativeChild(a,sa),NativeChild(b,sb)
            # Separate streams are captured into one Graph; priorities are not claimed to be active.
            controls={name:graph_pair(a,b,sa,sb,name) for name in ['a_only','b_only','serial']}
            for name,pack in controls.items():checks[pair+'/'+name]=verify(pack,refs)
            solo=statistics.median(measure(controls['a_only'])['a_end_ms'] for _ in range(9))
            scale=delay_scale(sb);scales.append(dict(pair=pair,cycles_per_ms=scale,a_solo_ms=solo))
            assert all(cap in [0,16,32,64,96,112] for cap in args.caps)
            for cap in ([0,16] if args.self_test else args.caps):
                handles=(ctypes.c_uint64*4)()
                bs=sb
                if cap:
                    assert lib.overlap_create(128-cap,handles)==0
                    bs=torch.cuda.ExternalStream(handles[1])
                current_b=b if not cap else NativeChild(original_b,bs)
                current_sa=sa if not cap or not args.exclusive else torch.cuda.ExternalStream(handles[0])
                current_a=a if current_sa is sa else NativeChild(original_a,current_sa)
                for fraction in [0,.25,.5]:
                    cycles=int(solo*fraction*scale)
                    key=pair+'/cap'+str(cap)+'/offset'+str(fraction)
                    print('BUILD',key,flush=True)
                    candidate=graph_pair(current_a,current_b,current_sa,bs,'parallel',cycles)
                    checks[key]=verify(candidate,refs)
                    delay=graph_pair(current_a,current_b,current_sa,bs,'delay_only',cycles)
                    if args.trace and cap==16 and fraction==0:
                        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
                        for label,pack in [('serial_full',controls['serial']),('candidate_cap16',candidate)]:
                            torch.cuda.nvtx.range_push(label);pack[0].replay();torch.cuda.synchronize();torch.cuda.nvtx.range_pop()
                        torch.cuda.cudart().cudaProfilerStop()
                    modes={**controls,'candidate':candidate,'delay_only':delay}
                    for _ in range(3):
                        for name,pack in modes.items():
                            pack[0].replay();torch.cuda.synchronize()
                    torch.cuda.synchronize()
                    for repeat in range(args.repeats):
                        names=list(modes)
                        if repeat%2:names.reverse()
                        row=dict(pair=pair,cap=cap,offset_fraction=fraction,cycles=cycles,repeat=repeat)
                        for name in names:row[name]=measure(modes[name])
                        all_rows.append(row)
                    print('DONE',key,flush=True)
                    save(args.out/'timing.json',all_rows);save(args.out/'checks.json',checks)
                    del modes,candidate,delay;gc.collect();torch.cuda.empty_cache()
                torch.cuda.synchronize();del bs,current_b,current_sa,current_a
                if cap:assert lib.overlap_destroy()==0
            del controls;gc.collect();torch.cuda.empty_cache()
        save(args.out/'delay_calibration.json',scales)
        save(args.out/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,
            device=str(torch.cuda.get_device_properties(0)),source_sha=sha256(__file__),
            bridge_sha=sha256(HERE/'artifacts/green_context_bridge.so'),peak_bytes=torch.cuda.max_memory_allocated(),
            exclusive=args.exclusive,profiled=args.trace,
            scope='isolated captured inputs; full-SM controls; shared subset or explicit exclusive partitions; no hardware-priority claim'))
        print('COMPLETE',flush=True)


if __name__=='__main__':main()
