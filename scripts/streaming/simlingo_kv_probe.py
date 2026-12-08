"""A1: native FlashAttention with dynamic/fixed KV, complete action output."""
import argparse
import inspect
import json
from pathlib import Path
import random
import textwrap
import time
import types

import torch
import triton.runtime.cache as triton_cache
from transformers.cache_utils import DynamicCache
from experiment_utils import clone, compare, save, sha256

triton_cache.default_dump_dir = lambda: '/tmp/triton_dump'
triton_cache.default_override_dir = lambda: '/tmp/triton_override'


class FixedKV(DynamicCache):
    """Fixed backing storage; expose only written prefix to native FlashAttention."""
    def __init__(self, config, capacity, dtype, device):
        super().__init__()
        shape = (1, config.num_key_value_heads, capacity,
                 config.hidden_size // config.num_attention_heads)
        self.key_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.zeros_like(x) for x in self.key_cache]
        self.start = 0
        self.capacity = capacity

    def get_seq_length(self, layer_idx=0):
        return self.start

    def update(self, key, value, layer_idx, cache_kwargs=None):
        end = self.start + key.shape[2]
        assert end <= self.capacity
        k, v = self.key_cache[layer_idx], self.value_cache[layer_idx]
        k[:, :, self.start:end].copy_(key)
        v[:, :, self.start:end].copy_(value)
        return k[:, :, :end], v[:, :, :end]


class CachedForward:
    def __init__(self, llm, mode, capacity=768, capture_stream=None):
        self.llm, self.mode = llm, mode
        self.capture_stream = capture_stream
        self.native = llm.forward
        self.fixed = FixedKV(llm.model.config, capacity, llm.model.dtype, 'cuda') if mode.startswith('fixed') else None
        self.graphs = {}
        self.allow_build = True
        self.reset()

    def reset(self):
        self.cache = self.fixed if self.fixed is not None else DynamicCache()
        self.seen = 0
        self.calls = []
        self.generation = True

    def __call__(self, embeddings, attention_mask=None, return_dict=True, position_ids=None):
        if self.mode in ('dynamic_language','fixed_graph_language') and not self.generation:
            self.calls.append(dict(full=embeddings.shape[1], new=embeddings.shape[1], action=True))
            return self.native(embeddings, attention_mask, return_dict, position_ids)
        end = embeddings.shape[1]
        x = embeddings[:, self.seen:]
        assert x.shape[1] > 0
        # All real examples are checked unpadded outside timing. Native action has no mask.
        pos = torch.arange(self.seen, end, device=x.device)
        if self.fixed is not None:
            self.fixed.start = self.seen
        def run(z, positions):
            y = self.llm.model(inputs_embeds=z, past_key_values=self.cache, use_cache=True,
                cache_position=positions, position_ids=positions.unsqueeze(0), attention_mask=None,
                output_hidden_states=True, return_dict=True)
            return y.hidden_states[-1], y.logits
        if self.mode.startswith('fixed_graph'):
            key = (self.seen, x.shape[1])
            if key not in self.graphs:
                assert self.allow_build, key
                sx, sp = x.clone(), pos.clone()
                stream = self.capture_stream if self.capture_stream is not None else torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2): run(sx, sp)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = run(sx, sp)
                stream.synchronize()
                self.graphs[key] = (graph, sx, sp, output)
            graph, sx, sp, output = self.graphs[key]
            sx.copy_(x); sp.copy_(pos); graph.replay()
        else:
            output = run(x, pos)
        self.calls.append(dict(full=end, new=x.shape[1], action=not self.generation, start=self.seen))
        self.seen = end
        return output


def synthetic():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=128, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
    cfg._attn_implementation = 'flash_attention_2'
    m = Qwen2ForCausalLM(cfg).cuda().bfloat16().eval()
    x = torch.randn(1, 12, 128, device='cuda', dtype=torch.bfloat16)
    ref = m(inputs_embeds=x, output_hidden_states=True).hidden_states[-1]
    cache = FixedKV(cfg, 32, x.dtype, x.device)
    chunks = []
    for start, end in [(0, 7), (7, 8), (8, 12)]:
        cache.start = start
        pos = torch.arange(start, end, device='cuda')
        y = m(inputs_embeds=x[:, start:end], past_key_values=cache, use_cache=True,
              cache_position=pos, position_ids=pos[None], output_hidden_states=True)
        chunks.append(y.hidden_states[-1])
    got = torch.cat(chunks, dim=1)
    assert torch.allclose(ref, got, atol=.04, rtol=.04)
    # Unwritten future storage must not be exposed, even if poisoned.
    for v in cache.key_cache + cache.value_cache: v[:, :, 12:].fill_(float('nan'))
    cache.start = 8
    pos = torch.arange(8, 12, device='cuda')
    again = m(inputs_embeds=x[:, 8:], past_key_values=cache, use_cache=True,
        cache_position=pos, position_ids=pos[None], output_hidden_states=True).hidden_states[-1]
    assert torch.equal(again, chunks[-1])
    # Future query cannot affect earlier queries.
    changed = x.clone(); changed[:, -1] += 1
    earlier = m(inputs_embeds=changed, output_hidden_states=True).hidden_states[-1][:, :-1]
    assert torch.equal(earlier, ref[:, :-1])
    return dict(full_vs_chunk=compare(ref.cpu(), got.cpu()), poison_exact=True, causal_future_exact=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=int,default=8)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--overlap',action='store_true')
    p.add_argument('--bounded-cap',type=int,choices=[0,16,32,48,64])
    p.add_argument('--trace-overlap',action='store_true')
    p.add_argument('--profiled-window',action='store_true')
    p.add_argument('--modes',nargs='+',default=['native_graph','dynamic_language','dynamic_full','fixed_eager','fixed_graph','fixed_graph_language'])
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    (a.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(2); torch.manual_seed(17)
    with torch.no_grad():
        save(a.out/'synthetic.json',synthetic())
        import extract_features as native
        import transformers.dynamic_module_utils as dynamic
        native.ROOT=a.out; dynamic.HF_MODULES_CACHE=str(a.out/'hf_modules')
        model,proc=native.load_model(); tok=proc.tokenizer if hasattr(proc,'tokenizer') else proc
        path=Path('/repo/research/feature_urgency/artifacts/pilot/town01_route_00_avoid/frames.json')
        rows=json.loads(path.read_text())[:a.frames]
        src=textwrap.dedent(inspect.getsource(native.driving_input))
        ns=dict(native.driving_input.__globals__)
        exec(compile(src.replace('What should the ego do next?','Predict the waypoints.'),'<direct>','exec'),ns)
        if a.manifest:
            selection=json.loads(a.manifest.read_text())['simlingo']
            assert len(selection)==a.frames
            examples=[]
            for selected in selection:
                frame_file=Path('/repo')/selected['frames_file']
                row=json.loads(frame_file.read_text())[selected['index']]
                assert sha256(frame_file.parent/row['image'])==selected['image_sha256']
                examples.append(ns['driving_input'](row,frame_file.parent,tok))
            save(a.out/'selection.json',selection)
        else:
            examples=[ns['driving_input'](r,path.parent,tok) for r in rows]
        llm=model.language_model
        observed=[]; forward=llm.forward
        def checked(embeddings, attention_mask=None, **kw):
            if attention_mask is not None: assert bool(attention_mask.bool().all()), 'padded input needs separate semantic audit'
            return forward(embeddings, attention_mask=attention_mask, **kw)
        llm.forward=checked
        native_refs=[clone(model(ex),'cpu') for ex in examples]
        llm.forward=forward
        from simlingo_interference_probe import install_lora, install_position
        from strong_projection import install
        install_lora(model); position=install_position(model); patches=install(model,'packed',torch.cuda.Stream())
        head=llm.model.base_model.model.lm_head
        head.forward=types.MethodType(lambda self,x:x.new_empty((*x.shape[:-1],0)),head)
        assert all(compare(r,clone(model(ex),'cpu'))['exact'] for ex,r in zip(examples,native_refs))
        forced=[]
        for index,ex in enumerate(examples):
            records=[]
            def recorded(embeddings, attention_mask=None, **kw):
                y=forward(embeddings,attention_mask=attention_mask,**kw)
                records.append((embeddings.clone(),y[0].clone()))
                return y
            llm.forward=recorded; model(ex);llm.forward=forward
            bank=CachedForward(llm,'dynamic_full');steps=[]
            for j,(embeds,ref) in enumerate(records):
                start=bank.seen;bank.generation=j<len(records)-1
                got,_=bank(embeds)
                ck=compare(ref[:,start:].cpu(),got.cpu())
                logits=torch.nn.functional.linear(ref[:,-1],model.adaptors.language.lm_head.weight)
                other=torch.nn.functional.linear(got[:,-1],model.adaptors.language.lm_head.weight)
                top=logits.float().topk(2).values
                steps.append(dict(start=start,new=got.shape[1],hidden=ck,
                    argmax_equal=bool((logits.argmax(-1)==other.argmax(-1)).all()),
                    native_logit_margin=float((top[:,0]-top[:,1]).min())))
            forced.append(dict(index=index,steps=steps))
        save(a.out/'teacher_forced.json',forced)
        import simlingo_fixed_modules as fixed
        from strong_baseline_probe import capture
        fixed.capture=capture
        from transformers.models.qwen2 import modeling_qwen2 as qwen
        native_flash=qwen._flash_attention_forward
        def unpadded_flash(*args, **kwargs):
            # All positions are ascending single-example positions, not packed sequences.
            kwargs['position_ids']=None
            return native_flash(*args, **kwargs)
        qwen._flash_attention_forward=unpadded_flash
        stream=torch.cuda.Stream()
        # Shared native vision graph for every mode, to isolate the cache change.
        encoder=model.vision_model.image_encoder.model; extract=encoder.extract_feature
        pixels=examples[0].camera_images.reshape(-1,3,448,448).clone()
        vp=capture(lambda:extract(pixels),torch.cuda.Stream())
        encoder.extract_feature=lambda x:vp['output']
        greedy=llm.greedy_sample
        banks={}
        for mode in a.modes:
            llm.forward=forward
            banks[mode]=fixed.LanguageGraphs(model,stream) if mode=='native_graph' else CachedForward(llm,mode)
            if mode=='fixed_graph_language':
                banks[mode].native=fixed.LanguageGraphs(model,stream)
        def trial(mode, ex):
            bank=banks[mode]; llm.forward=bank
            bank.calls=[]
            if isinstance(bank,CachedForward):
                def generated(*args,**kwargs):
                    bank.reset()
                    value=greedy(*args,**kwargs)
                    bank.generation=False
                    return value
                llm.greedy_sample=generated
            else: llm.greedy_sample=greedy
            with torch.cuda.stream(stream):
                vs,ve,ls,le=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
                vs.record(); pixels.copy_(ex.camera_images.reshape(pixels.shape)); vp['graph'].replay(); ve.record()
                ls.record(); output=model(ex); le.record(); le.synchronize()
                return output, dict(vision_ms=vs.elapsed_time(ve),language_ms=ls.elapsed_time(le),gpu_span_ms=vs.elapsed_time(le),calls=list(bank.calls))
        own={}; checks={}
        for mode in a.modes:
            outputs=[]; details=[]
            for ex,ref in zip(examples,native_refs):
                out,detail=trial(mode,ex); out=clone(out,'cpu')
                outputs.append(out); details.append(dict(**detail,vs_native=compare(ref,out)))
            own[mode]=outputs; checks[mode]=details
            assert all(x['vs_native']['finite'] for x in details)
            banks[mode].allow_build=False
            if mode=='fixed_graph_language':banks[mode].native.allow_build=False
            save(a.out/'checks.json',checks)
            print('READY',mode,'exact',sum(x['vs_native']['exact'] for x in details),'/',a.frames,flush=True)
        # Graph must reproduce its own fixed-buffer eager configuration.
        if 'fixed_graph' in own and 'fixed_eager' in own:
            graph_checks=[compare(x,y) for x,y in zip(own['fixed_eager'],own['fixed_graph'])]
            save(a.out/'graph_checks.json',graph_checks)
            assert all(c['exact'] and c['finite'] for c in graph_checks)
        timings=[]; rng=random.Random(107)
        for rep in range(a.repeats):
            modes=list(a.modes);rng.shuffle(modes)
            for mode in modes:
                torch.cuda.synchronize(); start=time.perf_counter(); outputs=[]; details=[]
                for ex in examples:
                    out,detail=trial(mode,ex);outputs.append(clone(out));details.append(detail)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                ck=[compare(x,clone(y,'cpu')) for x,y in zip(own[mode],outputs)]
                assert all(x['exact'] and x['finite'] for x in ck)
                timings.append(dict(repeat=rep,mode=mode,total_ms=elapsed,frames=details,checks=ck))
            save(a.out/'timings.json',timings)
            print('ROUND',rep,[(r['mode'],round(r['total_ms'],2)) for r in timings[-len(modes):]],flush=True)
        save(a.out/'complete.json',dict(frames=a.frames,repeats=a.repeats,modes=a.modes,
            scope='GPU-ready complete trajectories; shared vision graph; no CPU image preparation or H2D; sequential frames',
            torch=torch.__version__,cuda=torch.version.cuda,attention=llm.model.config._attn_implementation,
            script_sha=sha256(__file__), checkpoint_sha=sha256(native.CHECKPOINT),
            allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
            graph_shapes={k:[str(x) for x in v.graphs] for k,v in banks.items() if isinstance(v,CachedForward)}))
        torch.save(dict(references=native_refs,outputs=own),a.out/'outputs.pt')
        if a.overlap:
            assert not a.manifest and 'fixed_graph_language' in banks
            from simlingo_cached_overlap import run
            run(model,examples,banks['fixed_graph_language'],greedy,encoder,extract,pixels,vp,stream,
                own['fixed_graph_language'],a.out,a.repeats)
        if a.bounded_cap is not None:
            assert not a.manifest and 'fixed_graph_language' in banks
            if a.profiled_window:
                from simlingo_profiled_overlap import run
            else:
                from simlingo_bounded_overlap import run
            run(model,examples,banks['fixed_graph_language'],greedy,encoder,extract,pixels,vp,stream,
                own['fixed_graph_language'],a.out,a.repeats,a.bounded_cap,a.trace_overlap)
        print('PASS A1',flush=True)

if __name__=='__main__':main()
