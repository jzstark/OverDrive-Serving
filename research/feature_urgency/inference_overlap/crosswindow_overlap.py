"""Offline release gates: A never waits for B before A finishes. Native outputs required."""
import argparse
import ctypes
import faulthandler
import gc
import json
from pathlib import Path
import statistics
import time

import torch

from experiment_utils import clone, compare, describe, restore, save, sha256
from ordered_overlap import Chain, GraphMarker, capture_inputs, execute, calibrate

HERE = Path(__file__).resolve().parent


def release_plan(a, b, lookup, tolerance, quota):
    """Use solo-time estimates to propose gates; actual whole-chain timing decides acceptance."""
    elapsed, starts = 0., []
    for n in a.nodes:
        starts.append(elapsed)
        elapsed += lookup[n['kind'], b.nodes[0]['kind']]['a_ms']
    gates, ready, first = [], 0., 0
    for j, nb in enumerate(b.nodes):
        chosen = len(a.nodes)
        if j < quota:
            for i in range(first, len(a.nodes)):
                if starts[i] < ready:
                    continue
                row = lookup[a.nodes[i]['kind'], nb['kind']]
                # Symmetric pair efficiency, NOT a promise about A's completion time.
                if row['parallel_ms'] <= max(row['a_ms'], row['b_ms'])*(1+tolerance):
                    chosen = i
                    ready = starts[i] + row['b_ms']
                    break
        gates.append(chosen)
        first = chosen
    assert gates == sorted(gates) and len(gates) == len(b.nodes)
    return gates


def build_graph(a, b, gates, tail_stream=None, node_priority=False):
    assert len(gates) == len(b.nodes) and gates == sorted(gates)
    assert all(0 <= i <= len(a.nodes) for i in gates)
    graph, events = torch.cuda.CUDAGraph(), []
    if node_priority: graph.enable_debug_mode()
    ae, be = GraphMarker(), GraphMarker()
    maps, outputs = [{}, {}], [None, None]
    def call(node, index):
        def remap(v):
            if torch.is_tensor(v): return maps[index].get(id(v), v)
            if isinstance(v, tuple): return tuple(remap(x) for x in v)
            return v
        value = node['fn'](*remap(node['args']))
        def remember(old, new):
            if torch.is_tensor(old): maps[index][id(old)] = new
            elif isinstance(old, tuple):
                for x,y in zip(old,new): remember(x,y)
        remember(node['output'], value)
        outputs[index] = value
    j = 0
    with torch.cuda.graph(graph, stream=a.stream):
        for i in range(len(a.nodes)+1):
            if j < len(gates) and gates[j] == i:
                event = torch.cuda.Event(); events.append(event)
                event.record(a.stream)
                active = tail_stream if i == len(a.nodes) and tail_stream is not None else b.stream
                active.wait_event(event)
                if active is not b.stream:
                    previous = torch.cuda.Event(); events.append(previous)
                    previous.record(b.stream); active.wait_event(previous)
                with torch.cuda.stream(active):
                    while j < len(gates) and gates[j] == i:
                        call(b.nodes[j], 1); j += 1
                    if j == len(gates): be.record(active)
            if i < len(a.nodes):
                call(a.nodes[i], 0)
                if i == len(a.nodes)-1: ae.record(a.stream)
        done = torch.cuda.Event(); events.append(done)
        done.record(active); a.stream.wait_event(done)
        if node_priority:
            from priority_graph import captured_handle
            raw = captured_handle(a.stream)
    assert j == len(b.nodes)
    if node_priority:
        from priority_graph import PriorityGraph
        graph = PriorityGraph(graph, raw)
    return graph, ae, be, (events, outputs, maps)


def timing(mode):
    graph, ae, be, _ = mode
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    wall = time.perf_counter(); start.record(); graph.replay(); end.record(); end.synchronize()
    return dict(total_ms=start.elapsed_time(end), a_ms=ae.elapsed_from(start),
                b_ms=be.elapsed_from(start), wall_ms=(time.perf_counter()-wall)*1000)


def verify(mode, refs):
    for x in mode[3][1]: x.fill_(float('nan'))
    mode[0].replay(); torch.cuda.synchronize()
    checks = [compare(ref, y) for ref,y in zip(refs,mode[3][1])]
    assert all(c['exact'] and c['finite'] for c in checks), checks
    return checks


def simlingo(out, layers_count):
    model, layers, inputs = capture_inputs(out)
    chains, refs = [], []
    for label, record in zip(['A','B'], inputs):
        assert bool((torch.diff(record['kwargs']['position_ids'],dim=-1)>=0).all())
        chain = Chain(label, torch.cuda.Stream())
        value = execute(chain,layers,record,layers_count)
        ref = record['outputs'][layers_count-1]
        assert compare(ref,value)['exact']
        chains.append(chain); refs.append(ref)
    return model, chains, refs


def minddrive(out, expert, primary):
    from minddrive_experiment import initialize
    runtime, model, prepared, refs, histories = initialize(out)
    modules = dict(model.named_modules())
    captures = {}
    # Primary: older frame's expert FFN. Secondary: next frame's vision FFN.
    for index in [2,3]:
        calls = []; visual = []
        def expert_hook(mod,args,y): calls.append((mod,clone(args[0]),clone(y)))
        def visual_hook(mod,args,y): visual.append((mod,clone(args[0]),clone(y)))
        handles = [modules['lm_head.base_model.model.model.layers.0.mlp'].register_forward_hook(expert_hook),
                   modules['img_backbone.blocks.0.mlp'].register_forward_hook(visual_hook)]
        try:
            restore(model,histories[index-1]); metas,data=clone(prepared[index])
            model.simple_test(metas,**data)
        finally:
            for h in handles: h.remove()
        captures[index] = (calls,visual)
    model.lm_head.set_adapter(expert+'_expert')
    expert_index, visual_index = (2,3) if primary == 'expert' else (3,2)
    m,x,ar = captures[expert_index][0][0 if expert=='decision' else 1]
    a = Chain('A',torch.cuda.Stream())
    gate=a.op(0,'gate',m.gate_proj,x); gate=a.op(0,'silu',m.act_fn,gate)
    up=a.op(0,'up',m.up_proj,x); y=a.op(0,'multiply',torch.mul,gate,up)
    y=a.op(0,'down',m.down_proj,y)
    assert compare(ar,y)['exact']
    m,x,br = captures[visual_index][1][0]
    b = Chain('B',torch.cuda.Stream())
    x1=b.op(0,'w1',m.w1,x); x2=b.op(0,'w2',m.w2,x)
    h=b.op(0,'silu',m.act,x1); h=b.op(0,'multiply',torch.mul,h,x2)
    h=b.op(0,'norm',m.ffn_ln,h); h=b.op(0,'w3',m.w3,h)
    y=b.op(0,'drop',m.drop,h)
    assert compare(br,y)['exact']
    save(out/'segment_scope.json',dict(primary=primary,expert=expert+'_expert.layer0.mlp.frame'+str(expert_index),
         vision='vision.block0.mlp.frame'+str(visual_index),expert_input=describe(captures[expert_index][0][0 if expert=='decision' else 1][1]),
         vision_input=describe(x),scope='two native FFN segments, not complete expert or vision encoder'))
    return (model,[a,b],[ar,br]) if primary == 'expert' else (model,[b,a],[br,ar])


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    for name in ['crosswindow_overlap.py','ordered_overlap.py','experiment_utils.py','green_context_bridge.cpp','priority_graph.py']:
        (args.out/name).write_bytes((HERE/name).read_bytes())
    torch.set_num_threads(2); torch.manual_seed(0)
    if args.self_test:
        chains=[]; refs=[]
        for name,v in [('A',2.),('B',3.)]:
            c=Chain(name,torch.cuda.Stream()); x=torch.full((256,256),v,device='cuda')
            y=c.op(0,'mul',torch.mul,x,x); c.op(0,'add',torch.add,y,x)
            chains.append(c); refs.append(torch.full_like(x,v*v+v))
        owner=None
    elif args.workload=='simlingo': owner,chains,refs=simlingo(args.out,args.layers)
    else: owner,chains,refs=minddrive(args.out,args.expert,args.primary)
    a,b=chains
    if args.node_priority: a.stream,b.stream=torch.cuda.Stream(priority=-1),torch.cuda.Stream(priority=0)
    save(args.out/'chains.json',[[dict(layer=n['layer'],kind=n['kind'],output=describe(n['output'])) for n in c.nodes] for c in chains])
    original_streams=a.stream,b.stream
    baseline=build_graph(a,b,[len(a.nodes)]*len(b.nodes),node_priority=args.node_priority); verify(baseline,refs)
    if args.self_test:
        plans={'parallel':[0]*len(b.nodes),'delayed':[0,1],'quota_1':[0,2]}
    else:
        if args.calibration:
            rows=json.loads(args.calibration.read_text()); lookup={(r['a'],r['b']):r for r in rows}
            save(args.out/'calibration.json',rows)
            save(args.out/'calibration_origin.json',dict(path=str(args.calibration),sha=sha256(args.calibration)))
        else: lookup=calibrate(a,b,args.out)
        plans={'parallel':[0]*len(b.nodes)}
        for tol in [.02,.05,.10]:
            plans['cross_'+str(int(tol*100))]=release_plan(a,b,lookup,tol,len(b.nodes))
        if args.workload=='simlingo':
            for q in [9,30,90]: plans['quota_'+str(q)]=release_plan(a,b,lookup,.05,q)
        else:
            # Gate a prefix at the first A op, with all later B work deferred until A completes.
            for q in [1,2,4]: plans['quota_'+str(q)]=[0]*q+[len(a.nodes)]*(len(b.nodes)-q)
    save(args.out/'plans.json',plans)
    bridge=ctypes.CDLL(str(HERE/'artifacts/green_context_bridge.so'))
    bridge.overlap_create.argtypes=[ctypes.c_uint,ctypes.POINTER(ctypes.c_uint64)]
    all_rows=[]; checks={}
    for split in ([0,112] if args.self_test else ([ -112 ] if args.shared_cap else [0,112,96])):
        handles=(ctypes.c_uint64*4)()
        if split:
            status=bridge.overlap_create(abs(split),handles); assert status==0,(split,status)
            a.stream,b.stream=[torch.cuda.ExternalStream(handles[i]) for i in range(2)]
            if split < 0: a.stream = original_streams[0]
        candidates=dict(plans) if not split else {'parallel':plans['parallel'],
             'cross_5':plans.get('cross_5',plans['delayed'] if args.self_test else []),
             'partition_serial':[len(a.nodes)]*len(b.nodes)}
        if split:
            candidates.update({name+'_promote':gates for name,gates in plans.items() if name.startswith('quota_')})
        for name,gates in candidates.items():
            key=('cap16' if split < 0 else str(split))+'_'+name
            if args.only and key not in args.only: continue
            begin=time.perf_counter(); candidate=build_graph(a,b,gates,original_streams[1] if name.endswith('_promote') else None,args.node_priority)
            checks[key]=verify(candidate,refs)
            if args.node_priority:
                save(args.out/(key+'_priorities.json'),dict(baseline=baseline[0].priorities,candidate=candidate[0].priorities,flags=8))
            build_ms=1000*(time.perf_counter()-begin)
            for _ in range(3): baseline[0].replay(); candidate[0].replay()
            torch.cuda.synchronize()
            for repeat in range(args.repeats):
                order=[('baseline',baseline),('candidate',candidate)]
                if repeat%2: order.reverse()
                row=dict(config=key,repeat=repeat,split=([128,16] if split < 0 else list(handles)[2:]) if split else [128,128],
                         gated_before_a_end=sum(g<len(a.nodes) for g in gates),build_ms=build_ms)
                for label,mode in order: row[label]=timing(mode)
                all_rows.append(row)
            save(args.out/'timing.json',all_rows); save(args.out/'checks.json',checks)
            subset=[r for r in all_rows if r['config']==key]
            print('RESULT',key,'total',statistics.median(r['candidate']['total_ms'] for r in subset),
                  'A',statistics.median(r['candidate']['a_ms'] for r in subset),
                  'A_ratio',statistics.median(r['candidate']['a_ms']/r['baseline']['a_ms'] for r in subset),flush=True)
            if args.trace:
                torch.cuda.cudart().cudaProfilerStart()
                for label,mode in [('baseline',baseline),(key,candidate)]:
                    torch.cuda.nvtx.range_push('CROSS_'+label); mode[0].replay()
                    torch.cuda.synchronize(); torch.cuda.nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()
            del candidate; gc.collect(); torch.cuda.empty_cache()
        torch.cuda.synchronize(); a.stream,b.stream=original_streams
        if split: assert bridge.overlap_destroy()==0
    save(args.out/'environment.json',dict(workload=args.workload,layers=args.layers,expert=args.expert,primary=args.primary,
         torch=torch.__version__,cuda=torch.version.cuda,device=str(torch.cuda.get_device_properties(0)),
         peak_bytes=torch.cuda.max_memory_allocated(),tf32=torch.backends.cuda.matmul.allow_tf32,
         source_sha=sha256(__file__),bridge_sha=sha256(HERE/'artifacts/green_context_bridge.so'),node_priority=args.node_priority,
         scope='static release gates; no B-to-A dependency before A completes; offline schedule cost excluded'))
    print('COMPLETE',flush=True)


if __name__=='__main__':
    faulthandler.enable()
    p=argparse.ArgumentParser(); p.add_argument('workload',choices=['simlingo','minddrive'])
    p.add_argument('--out',type=Path,required=True); p.add_argument('--layers',type=int,default=24)
    p.add_argument('--expert',choices=['action','decision'],default='action')
    p.add_argument('--primary',choices=['expert','vision'],default='expert')
    p.add_argument('--shared-cap',action='store_true')
    p.add_argument('--node-priority',action='store_true')
    p.add_argument('--repeats',type=int,default=51); p.add_argument('--calibration',type=Path)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--only',nargs='+'); p.add_argument('--trace',action='store_true')
    with torch.inference_mode(): run(p.parse_args())
