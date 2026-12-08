"""Real-input operator replay: isolated timing, counter ranges, and pair interference.

No model edits persist. Native captured outputs validate every replay before timing.
Inputs are independent immutable snapshots, not an integrated streaming scheduler.
"""
import argparse
import math
import os
from pathlib import Path
import statistics
import sys

import torch
import torch.nn.functional as F

from experiment_utils import clone, compare, describe, save, sha256, tensors

HERE = Path(__file__).resolve().parent


class Cases:
    def __init__(self):
        self.items = {}

    def add(self, name, fn, args, kwargs, output, kind, weight=None, overwrite=False):
        if name in self.items and not overwrite:
            return
        before={p:dict(shape=list(t.shape),stride=list(t.stride()),storage_offset=t.storage_offset())
                for p,t in tensors((args,kwargs)).items() if t.ndim>0}
        args, kwargs = clone(args), clone(kwargs)
        after={p:dict(shape=list(t.shape),stride=list(t.stride()),storage_offset=t.storage_offset())
               for p,t in tensors((args,kwargs)).items() if t.ndim>0}
        theory = {'kind': kind, 'flops': None, 'logical_bytes': None}
        x = args[0]
        if kind == 'linear':
            k, n = weight.shape[1], weight.shape[0]
            m = x.numel() // k
            theory.update(M=m, N=n, K=k, flops=2*m*n*k,
                          logical_bytes=x.element_size()*(m*k+n*k+m*n))
        elif kind == 'sdpa':
            q, k, v = args[:3]
            # Dense QK and AV equivalent; causal attention may skip roughly half.
            b = math.prod(q.shape[:-2]); l, d = q.shape[-2:]; s = k.shape[-2]
            theory.update(flops=2*b*l*s*(d+v.shape[-1]),
                          logical_bytes=sum(t.numel()*t.element_size() for t in [q,k,v,output]),
                          convention='dense-equivalent QK+AV; excludes softmax; causal skips not deducted')
        elif kind == 'packed_attention':
            q,kv=args[:2];b,l,h,d=q.shape;s=kv.shape[1]
            y=output[0]
            theory.update(flops=4*b*h*l*s*d,
                          logical_bytes=sum(t.numel()*t.element_size() for t in [q,kv,y]),
                          convention='noncausal QK+AV; FP32 module boundary, FP16 attention core; excludes softmax/casts')
        elif kind == 'flash_attention':
            q,k,v=args[:3];b,l,h,d=q.shape;s=k.shape[1]
            theory.update(flops=4*b*h*l*s*d,
                          logical_bytes=sum(t.numel()*t.element_size() for t in [q,k,v,output]),
                          convention='dense-equivalent QK+AV; causal triangle/softmax not deducted/included; GQA bytes use actual KV heads')
        elif kind == 'rope':
            theory.update(flops=3.5*x.numel(), logical_bytes=2*x.numel()*x.element_size(),
                          convention='approximate 2 multiplies + add + half negation; bytes exclude position tables and intermediates')
        elif kind == 'norm':
            theory.update(flops=7*x.numel(), logical_bytes=2*x.numel()*x.element_size(),
                          convention='approximate layernorm FLOPs; RMSNorm differs; bytes exclude intermediates/parameters')
        self.items[name] = dict(call=lambda: fn(*args, **kwargs), reference=clone(output),
            metadata=dict(inputs=describe(args), kwargs=describe(kwargs), output=describe(output), theory=theory,
                          original_layout=before,replay_layout=after,
                          strides_preserved=all(v['stride']==after[k]['stride'] for k,v in before.items())))


def capture_minddrive(out, cases):
    from minddrive_experiment import initialize
    from experiment_utils import restore
    runtime, model, prepared, refs, histories = initialize(out)
    modules = dict(model.named_modules())
    selected = {
        'vision_w1': 'img_backbone.blocks.0.mlp.w1',
        'vision_w2': 'img_backbone.blocks.0.mlp.w2',
        'vision_w3': 'img_backbone.blocks.0.mlp.w3',
        'vision_o': 'img_backbone.blocks.0.attn.proj',
        'vision_window_attention': 'img_backbone.blocks.0.attn.inner_attn',
        'vision_global_attention': 'img_backbone.blocks.2.attn.inner_attn',
        'vision_rope_window': 'img_backbone.rope_win',
        'vision_rope_global': 'img_backbone.rope_glb',
        'vision_norm': 'img_backbone.blocks.0.norm1',
        'vision_ffn_norm': 'img_backbone.blocks.0.mlp.ffn_ln',
        'vision_silu': 'img_backbone.blocks.0.mlp.act',
        'expert_down': 'lm_head.base_model.model.model.layers.0.mlp.down_proj',
        'expert_up': 'lm_head.base_model.model.model.layers.0.mlp.up_proj',
        'expert_q': 'lm_head.base_model.model.model.layers.0.self_attn.q_proj.base_layer',
        'expert_norm': 'lm_head.base_model.model.model.layers.0.input_layernorm',
        'expert_logits': 'lm_head.base_model.model.lm_head',
    }
    handles = []
    counts = {}
    for label, path in selected.items():
        module = modules[path]
        def hook(mod, args, kwargs, result, label=label):
            counts[label] = counts.get(label, 0)+1
            name = label
            if label.startswith('expert'):
                name = ('decision_' if counts[label] == 1 else 'action_')+label[7:]
                if counts[label] > 2: return
            kind = ('linear' if isinstance(mod, torch.nn.Linear) else
                    'rope' if 'rope' in name else 'norm' if 'norm' in name else
                    'packed_attention' if name in ('vision_window_attention','vision_global_attention') else 'module')
            cases.add(name, mod, args, kwargs, result, kind, getattr(mod, 'weight', None))
        handles.append(module.register_forward_hook(hook, with_kwargs=True))
    # EVA's Q/K/V use F.linear directly, bypassing Linear.forward hooks.
    qkv = {getattr(modules['img_backbone.blocks.0.attn'], p+'_proj').weight.data_ptr(): p
           for p in ['q','k','v']}
    original_linear, original_sdpa = F.linear, F.scaled_dot_product_attention
    scope = {'active': False, 'count': 0}
    first = modules['lm_head.base_model.model.model.layers.0.self_attn']
    def enter(*_): scope.update(active=True, count=scope['count']+1)
    def leave(*_): scope['active'] = False
    handles.extend([first.register_forward_pre_hook(enter), first.register_forward_hook(leave)])
    def linear(input, weight, bias=None):
        y = original_linear(input,weight,bias)
        if weight.data_ptr() in qkv:
            cases.add('vision_'+qkv[weight.data_ptr()], original_linear, (input,weight,bias), {}, y, 'linear', weight)
        return y
    def sdpa(*args, **kwargs):
        y = original_sdpa(*args, **kwargs)
        if scope['active']:
            label = 'decision_attention' if scope['count']==1 else 'action_attention'
            cases.add(label, original_sdpa, args, kwargs, y, 'sdpa')
        return y
    F.linear, F.scaled_dot_product_attention = linear, sdpa
    try:
        restore(model, histories[1])
        metas, data = clone(prepared[2])
        model.simple_test(metas, **data)
    finally:
        F.linear, F.scaled_dot_product_attention = original_linear, original_sdpa
        for h in handles: h.remove()
    # Retain model to keep module parameters alive; adapter state is not mutated again.
    return model


def capture_simlingo(out, cases):
    feature_root=HERE.parent if (HERE.parent/'extract_features.py').exists() else Path('/repo/research/feature_urgency')
    sys.path.insert(0, str(feature_root))
    import extract_features as native
    import transformers.dynamic_module_utils as dynamic
    native.ROOT = out
    dynamic.HF_MODULES_CACHE = str(out/'hf_modules')
    os.environ['HF_MODULES_CACHE'] = str(out/'hf_modules')
    torch.set_num_threads(2)
    model, processor = native.load_model()
    tokenizer = processor.tokenizer if hasattr(processor,'tokenizer') else processor
    frames = feature_root/'artifacts/pilot/town01_route_00_avoid/frames.json'
    row = __import__('json').loads(frames.read_text())[0]
    example = native.driving_input(row, frames.parent, tokenizer)
    prefix = 'language_model.model.base_model.model.model.layers.0.'
    chosen = {
        'ffn_down':prefix+'mlp.down_proj.base_layer',
        'ffn_up':prefix+'mlp.up_proj.base_layer',
        'q':prefix+'self_attn.q_proj.base_layer',
        'lora_a':prefix+'mlp.down_proj.lora_A.default',
        'lora_b':prefix+'mlp.down_proj.lora_B.default',
        'norm':prefix+'input_layernorm',
        'logits':'language_model.model.base_model.model.lm_head',
    }
    modules = dict(model.named_modules())
    save(out/'module_names.json', list(modules))
    handles=[]; scope={'step':0, 'generating':False, 'attention':False}; shapes=[]
    greedy, forward = model.language_model.greedy_sample, model.language_model.forward
    def g(*a, **kw):
        scope['generating']=True
        try: return greedy(*a, **kw)
        finally: scope['generating']=False
    def f(*a, **kw):
        scope['step']+=1
        x=a[0] if a else kw['embeddings']
        shapes.append(list(x.shape))
        return forward(*a, **kw)
    model.language_model.greedy_sample=g; model.language_model.forward=f
    def phase():
        return 'early' if scope['step']==1 else 'late' if scope['generating'] else 'action'
    for label,path in chosen.items():
        mod=modules[path]
        def hook(mod,args,kwargs,y,label=label):
            p=phase()
            if p!='early' and label not in ('ffn_down','logits','norm'): return
            cases.add(p+'_'+label,mod,args,kwargs,y,'linear' if hasattr(mod,'weight') and mod.weight.ndim==2 else 'norm',
                      getattr(mod,'weight',None),overwrite=p=='late')
        handles.append(mod.register_forward_hook(hook,with_kwargs=True))
    first=modules[prefix+'self_attn']
    def enter(*_): scope['attention']=True
    def leave(*_): scope['attention']=False
    handles.extend([first.register_forward_pre_hook(enter),first.register_forward_hook(leave)])
    original=F.scaled_dot_product_attention
    attention_module=sys.modules[type(first).__module__]
    original_flash=getattr(attention_module,'_flash_attention_forward',None)
    flash_functions={}
    if original_flash is not None:
        flash_module=sys.modules[original_flash.__module__]
        for function_name in ['flash_attn_func']:
            original_core=getattr(flash_module,function_name)
            flash_functions[function_name]=original_core
            def flash(*a,original_core=original_core,**kw):
                y=original_core(*a,**kw)
                if scope['attention']:
                    cases.add(phase()+'_attention_core',original_core,a,kw,y,'flash_attention',overwrite=phase()=='late')
                return y
            setattr(flash_module,function_name,flash)
    original_linear=F.linear
    logits_pointer=modules['language_model.model.base_model.model.lm_head'].weight.data_ptr()
    def linear(input,weight,bias=None):
        y=original_linear(input,weight,bias)
        if weight.data_ptr()==logits_pointer and input.ndim==2 and input.shape[0]==1:
            cases.add('last_token_logits',original_linear,(input,weight,bias),{},y,'linear',weight)
        return y
    def sdpa(*a,**kw):
        y=original(*a,**kw)
        if scope['attention']: cases.add(phase()+'_attention',original,a,kw,y,'sdpa',overwrite=phase()=='late')
        return y
    F.scaled_dot_product_attention=sdpa
    F.linear=linear
    try: result=model(example)
    finally:
        F.scaled_dot_product_attention=original
        F.linear=original_linear
        if original_flash is not None:
            for function_name,original_core in flash_functions.items():setattr(flash_module,function_name,original_core)
        model.language_model.greedy_sample=greedy; model.language_model.forward=forward
        for h in handles: h.remove()
    save(out/'provenance.json',dict(checkpoint_sha=sha256(native.CHECKPOINT),image_sha=sha256(frames.parent/row['image']),
         frame=row,forward_shapes=shapes,language=result[2],torch=torch.__version__,cuda=torch.version.cuda))
    return model


def event_time(fn, count=1):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(count): y=fn()
    b.record(); b.synchronize()
    return a.elapsed_time(b)/count


def graph_call(fn, stream, unroll=1):
    with torch.cuda.stream(stream):
        for _ in range(3): fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for _ in range(unroll): result=fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph,result


def run(out, cases, mode, pair_unroll=20):
    metadata={}
    for name,item in cases.items.items():
        check=compare(item['reference'],item['call']())
        metadata[name]={**item['metadata'],'check':check}
        print('CAPTURE',name,check['exact'],flush=True)
        if not check['exact']: raise AssertionError((name,check))
    save(out/'cases.json',metadata)
    if mode=='counters':
        # Warm each case outside capture. NCU kernel replay uses its default cache flush.
        for name,item in cases.items.items():
            for _ in range(3): item['call']()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push('PROBE_'+name)
            torch.cuda.cudart().cudaProfilerStart()
            item['call']()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            torch.cuda.nvtx.range_pop()
            print('COUNTERS',name,flush=True)
        return
    streams=[torch.cuda.Stream(),torch.cuda.Stream()]
    graphs={}; timing=[]
    # > L2, written outside measured intervals: cold-ish input/cache sensitivity check.
    flush=torch.zeros(128*1024*1024,device='cuda',dtype=torch.float32)
    for name,item in cases.items.items():
        fn=item['call']; graph,y=graph_call(fn,streams[0])
        bulk,_=graph_call(fn,streams[0],20)
        assert compare(item['reference'],y)['exact']
        graphs[name]=(graph,y)
        warm=[event_time(bulk.replay)/20 for _ in range(7)]
        cold=[]
        for _ in range(7):
            flush.add_(1); torch.cuda.synchronize()
            cold.append(event_time(graph.replay))
        timing.append(dict(name=name,warm_ms=warm,cold_ms=cold,
                           median_warm_ms=statistics.median(warm),median_cold_ms=statistics.median(cold)))
        save(out/'timing.json',timing)
        print('TIMING',name,round(statistics.median(warm),4),round(statistics.median(cold),4),flush=True)
    del flush
    if 'vision_w1' in cases.items:
        pairs=[('vision_w1',n) for n in ['vision_rope_window','vision_rope_global','vision_norm',
               'vision_window_attention','vision_global_attention','decision_attention','decision_down','vision_w2'] if n in cases.items]
        pairs += [('decision_down','vision_rope_window')]
        # Added after independent counters: DRAM-heavy vs lower-L2/other-pipe candidates.
        pairs += [('vision_w1','vision_silu'),('vision_w3','vision_rope_window'),
                  ('vision_global_attention','vision_rope_window'),('vision_rope_window','vision_rope_global')]
    else:
        pairs=[('early_ffn_down',n) for n in ['early_norm','early_lora_a','early_lora_b','early_attention_core','early_logits','last_token_logits'] if n in cases.items]
    rows=[]
    torch.cuda.cudart().cudaProfilerStart()
    for an,bn in pairs:
        # Different graph instances and outputs; shared input/weights are read-only.
        ga,ya=graph_call(cases.items[an]['call'],streams[0],pair_unroll)
        gb,yb=graph_call(cases.items[bn]['call'],streams[1],pair_unroll)
        for repeat in range(7):
            for mode in (['A','B','serial','parallel'] if repeat%2==0 else ['parallel','serial','B','A']):
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push('PAIR_'+an+'__'+bn+'__'+mode)
                start,ea,eb,end=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
                start.record()
                streams[0].wait_event(start); streams[1].wait_event(start)
                if mode!='B':
                    with torch.cuda.stream(streams[0]):
                        ga.replay()
                        ea.record()
                if mode=='serial': streams[1].wait_event(ea)
                if mode!='A':
                    with torch.cuda.stream(streams[1]):
                        gb.replay()
                        eb.record()
                if mode!='B': torch.cuda.current_stream().wait_event(ea)
                if mode!='A': torch.cuda.current_stream().wait_event(eb)
                end.record();end.synchronize()
                torch.cuda.nvtx.range_pop()
                rows.append(dict(a=an,b=bn,repeat=repeat,mode=mode,pair_unroll=pair_unroll,
                                 ms=start.elapsed_time(end)/pair_unroll,
                                 a_finish_ms=start.elapsed_time(ea)/pair_unroll if mode!='B' else None,
                                 b_finish_ms=start.elapsed_time(eb)/pair_unroll if mode!='A' else None))
        assert compare(cases.items[an]['reference'],ya)['exact']
        assert compare(cases.items[bn]['reference'],yb)['exact']
        save(out/'pairs.json',rows)
        print('PAIR',an,bn,flush=True)
    torch.cuda.cudart().cudaProfilerStop()


def main():
    p=argparse.ArgumentParser();p.add_argument('workload');p.add_argument('mode',choices=['timing','counters'])
    p.add_argument('--partition-only',action='store_true');p.add_argument('--reverse-partitions',action='store_true')
    p.add_argument('--pair-unroll',type=int,default=20)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'resource_probe_source.py').write_text(Path(__file__).read_text())
    torch.manual_seed(0)
    cases=Cases()
    with torch.inference_mode():
        model=globals()['capture_'+args.workload](args.out,cases)
        # Achievable reference points, not a claim of absolute hardware peaks.
        for dtype,label in [(torch.float32,'fp32'),(torch.bfloat16,'bf16')]:
            x=torch.randn(4096,4096,device='cuda',dtype=dtype)
            w=torch.randn_like(x)
            cases.add('calibration_'+label,F.linear,(x,w),{},F.linear(x,w),'linear',w)
        x=torch.zeros(32*1024*1024,device='cuda')
        cases.add('calibration_copy',torch.clone,(x,),{},x.clone(),'copy')
        cases.items['calibration_copy']['metadata']['theory']['logical_bytes']=2*x.numel()*x.element_size()
        save(args.out/'environment.json',dict(script_sha=sha256(__file__),device=str(torch.cuda.get_device_properties(0)),
             torch=torch.__version__,cuda=torch.version.cuda,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
             cudnn_tf32=torch.backends.cudnn.allow_tf32,case_count=len(cases.items)))
        if not args.partition_only:run(args.out,cases,args.mode,args.pair_unroll)
        if args.mode=='timing' and args.workload=='minddrive':
            from resource_partition import run as partition
            partition(args.out,cases,reverse=args.reverse_partitions)


if __name__=='__main__':main()
