import inspect
import statistics
import textwrap
import time
import types

import torch

from experiment_utils import clone, compare, describe, outputs, restore, save, state


def e1(out, model, prepared, refs, histories):
    original = model.position_embeding
    source = textwrap.dedent(inspect.getsource(original))
    assert source.count("data['lidar2img'].inverse()") == 1
    source = source.replace("data['lidar2img'].inverse()", "data['_overlap_img2lidar']")
    ns = dict(original.__func__.__globals__)
    exec(compile(source, '<experiment_position_inverse>', 'exec'), ns)
    replacement = types.MethodType(ns['position_embeding'], model)
    (out/'position_wrapper.py.txt').write_text(source)
    rows=[]
    with torch.inference_mode():
        for repeat in range(3):
            modes=['native','early_inverse'] if repeat%2==0 else ['early_inverse','native']
            for mode in modes:
                model.position_embeding = original if mode=='native' else replacement
                restore(model,histories[1])
                for i in range(2,len(prepared)):
                    metas,data=clone(prepared[i])
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    if mode=='early_inverse':
                        data['_overlap_img2lidar']=data['lidar2img'].inverse()
                    result=model.simple_test(metas,**data)
                    torch.cuda.synchronize()
                    ms=(time.perf_counter()-start)*1000
                    row=dict(mode=mode,repeat=repeat,index=i,ms=ms,
                             output=compare(refs[i],outputs(result)),state=compare(histories[i],state(model)))
                    rows.append(row)
                    print('E1',mode,repeat,i,round(ms,2),row['output']['exact'],row['state']['exact'],flush=True)
    model.position_embeding=original
    save(out/'e1.json',rows)


def capture_groups(model,prepared,histories):
    names={
        'vision_block':'img_backbone.blocks.0',
        'vision_mlp':'img_backbone.blocks.0.mlp',
        'vision_rope':'img_backbone.rope_win',
        'map_block':'map_head.transformer.query_decoder._layers.0',
        'object_block':'pts_bbox_head.transformer.query_decoder._layers.0',
        'language':'lm_head.base_model.model.model.layers.0',
    }
    modules=dict(model.named_modules())
    captures={}
    for index in [2,3]:
        slots={}
        handles=[]
        def make_hook(name):
            def hook(module,args,kwargs,result):
                key=name
                if name=='language':
                    key='decision_block' if 'decision_block' not in slots else 'action_block'
                if key not in slots:
                    slots[key]=(module,clone(args),clone(kwargs),clone(result))
            return hook
        for name,path in names.items():
            handles.append(modules[path].register_forward_hook(make_hook(name),with_kwargs=True))
        restore(model,histories[index-1])
        metas,data=clone(prepared[index])
        with torch.inference_mode():
            model.simple_test(metas,**data)
        torch.cuda.synchronize()
        for h in handles:
            h.remove()
        captures[index]=slots
    return captures


def operation(capture):
    module,args,kwargs,reference=capture
    # These captures are from stateless block calls, not full history-updating heads.
    def call():
        return module(*args,**kwargs)
    return call,reference


def measure_pair(a,b,mode,streams):
    s0,sa,sb=streams
    torch.cuda.synchronize()
    start,ea,eb,end=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    wall=time.perf_counter()
    start.record(s0)
    sa.wait_event(start)
    sb.wait_event(start)
    if mode in ('A','serial','parallel'):
        with torch.cuda.stream(sa):
            ya=a()
            ea.record()
    if mode in ('B','serial','parallel'):
        if mode=='serial':
            sb.wait_event(ea)
        with torch.cuda.stream(sb):
            yb=b()
            eb.record()
    if mode!='B':
        s0.wait_event(ea)
    if mode!='A':
        s0.wait_event(eb)
    end.record(s0)
    end.synchronize()
    return dict(ms=start.elapsed_time(end),wall_ms=(time.perf_counter()-wall)*1000,
                a_completed_ms=None if mode=='B' else start.elapsed_time(ea),
                b_completed_ms=None if mode=='A' else start.elapsed_time(eb))


def e2(out,model,prepared,refs,histories,graph=False):
    with torch.inference_mode():
        captured=capture_groups(model,prepared,histories)
        save(out/'group_shapes.json',{str(i):{k:describe((v[1],v[2],v[3])) for k,v in slots.items()}
                                     for i,slots in captured.items()})
        pairs=[('vision_block','vision_block'),('vision_mlp','vision_rope'),
               ('vision_block','map_block'),('vision_block','object_block'),
               ('vision_block','decision_block'),('vision_block','action_block')]
        streams=[torch.cuda.current_stream(),torch.cuda.Stream(),torch.cuda.Stream()]
        rows=[]
        correctness=[]
        for an,bn in pairs:
            model.lm_head.set_adapter('decision_expert' if bn=='decision_block' else 'action_expert')
            a,ar=operation(captured[3][an])
            b,br=operation(captured[2][bn])
            for name,fn,ref in [(an,a,ar),(bn,b,br)]:
                check=compare(ref,fn())
                correctness.append(dict(pair=[an,bn],operation=name,check=check))
                assert check['exact'], (name,check)
            graph_objects=[]
            if graph:
                def captured_call(fn,ref,stream):
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            fn()
                    torch.cuda.synchronize()
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=stream):
                        result=fn()
                    g.replay()
                    torch.cuda.synchronize()
                    check=compare(ref,result)
                    assert check['exact'],check
                    graph_objects.append((g,result))
                    def replay():
                        g.replay()
                        return result
                    return replay
                a=captured_call(a,ar,streams[1])
                b=captured_call(b,br,streams[2])
            torch.cuda.synchronize()
            for mode in ['A','B','serial','parallel']:
                for _ in range(5):
                    measure_pair(a,b,mode,streams)
            for block in range(3):
                modes=['A','B','serial','parallel']
                modes=modes[block:]+modes[:block]
                for mode in modes:
                    samples=[measure_pair(a,b,mode,streams) for _ in range(20)]
                    rows.append(dict(pair=[an,bn],block=block,mode=mode,samples=samples))
                    print('E2',an,bn,block,mode,round(statistics.median(x['ms'] for x in samples),4),flush=True)
            save(out/'e2.json',dict(rows=rows,correctness=correctness,cuda_graph=graph))
        save(out/'capabilities.json',dict(torch_cuda=torch.version.cuda,
             green_context='not configured in the frozen CUDA 11.8 runtime; ordinary streams tested',
             hardware_counters='not required for timing and correctness'))


def run(mode,out,runtime,model,prepared,refs,histories):
    if mode=='trace_pairs':
        from minddrive_verify import trace_pairs
        trace_pairs(out,model,prepared,histories)
    elif mode=='green':
        from minddrive_green import green
        green(out,model,prepared,histories)
    elif mode=='verify':
        from minddrive_verify import verify
        verify(out,runtime,model,prepared,refs,histories)
    elif mode=='single':
        e1(out,model,prepared,refs,histories)
    elif mode in ('pairs','pairs_graph'):
        e2(out,model,prepared,refs,histories,graph=mode=='pairs_graph')
    elif mode=='cpu_overlap':
        from adapters.minddrive.native import batch_for_index
        rows=[]
        with torch.inference_mode():
            for repeat in range(3):
                for m in (['serial','overlap'] if repeat%2==0 else ['overlap','serial']):
                    for index in range(2,8):
                        img=clone(prepared[index][1]['img'])
                        torch.cuda.synchronize()
                        t=time.perf_counter()
                        if m=='serial':
                            batch=batch_for_index(runtime,index)
                            features=model.extract_feat(img)
                        else:
                            features=model.extract_feat(img)
                            batch=batch_for_index(runtime,index)
                        torch.cuda.synchronize()
                        ms=(time.perf_counter()-t)*1000
                        rows.append(dict(mode=m,repeat=repeat,index=index,ms=ms))
                    print('CPU',repeat,m,round(statistics.median(r['ms'] for r in rows if r['repeat']==repeat and r['mode']==m),2),flush=True)
        save(out/'cpu_overlap.json',rows)
    else:
        from minddrive_pipeline import run_pipeline
        run_pipeline(mode,out,runtime,model,prepared,refs,histories)
