"""vLLM worker-local real-input replay; recapture native piecewise graphs per SM context."""
import copy
from pathlib import Path
from unittest.mock import patch
import torch
from vllm.compilation.cuda_piecewise_backend import CUDAPiecewiseBackend
from vllm.forward_context import get_forward_context,set_forward_context
from vllm_toolbox_inspection import ToolboxInspection
from sm_partition_pair import run,cpu,check,save

BACKENDS=[]
_init=CUDAPiecewiseBackend.__init__
def tracked_init(self,*args,**kwargs):
    _init(self,*args,**kwargs);BACKENDS.append(self)
CUDAPiecewiseBackend.__init__=tracked_init


def clone(value):
    if isinstance(value,torch.Tensor):return value.clone()
    if isinstance(value,dict):return {k:clone(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(clone(v) for v in value)
    if isinstance(value,list):return [clone(v) for v in value]
    return copy.deepcopy(value)


class SMInspection(ToolboxInspection):
    def sm_record(self,vision=False):
        runner=self.model_runner;model=runner.model
        if vision:
            self.sm_visual=None
            def visual_hook(module,args,kwargs):
                if self.sm_visual is None:self.sm_visual=(clone(args),clone(kwargs))
            self.sm_vhandle=model.visual.register_forward_pre_hook(visual_hook,with_kwargs=True)
            return {'recording':'next real visual input'}
        self.sm_calls=[];self.sm_kv=None
        def before(module,args,kwargs):
            context=get_forward_context();metadata=context.attn_metadata
            if not metadata or len(self.sm_calls)>=8:return
            m=next(iter(metadata.values()))
            if m.num_actual_tokens>17:return
            block_size=self.vllm_config.cache_config.block_size
            blocks=m.block_table[:1,:(m.max_seq_len+block_size-1)//block_size].flatten().unique().long()
            blocks=blocks[blocks>=0]
            if self.sm_kv is None:
                self.sm_blocks=blocks
                assert all(k.ndim==5 and k.shape[0]==2 for k in runner.kv_caches),[tuple(k.shape) for k in runner.kv_caches]
                self.sm_kv=[k.index_select(1,blocks).clone() for k in runner.kv_caches]
                self.sm_rng=torch.cuda.get_rng_state().clone()
            else:
                new=blocks[~torch.isin(blocks,self.sm_blocks)]
                if new.numel():
                    self.sm_blocks=torch.cat((self.sm_blocks,new))
                    self.sm_kv=[torch.cat((saved,k.index_select(1,new).clone()),dim=1) for saved,k in zip(self.sm_kv,runner.kv_caches)]
            self.sm_calls.append(dict(args=clone(args),kwargs=clone(kwargs),metadata=copy.deepcopy(metadata),
                live_args=args,live_kwargs=kwargs,num_tokens=kwargs['positions'].shape[-1],actual=m.num_actual_tokens))
        def after(module,args,kwargs,result):
            if self.sm_calls and 'reference' not in self.sm_calls[-1]:
                row=self.sm_calls[-1]
                row['reference']=cpu(model.compute_logits(result[:row['actual']],None).argmax(-1))
                if len(self.sm_calls)==8:
                    self.sm_state_reference=cpu([k.index_select(1,self.sm_blocks) for k in runner.kv_caches])
        self.sm_handles=[model.register_forward_pre_hook(before,with_kwargs=True),model.register_forward_hook(after,with_kwargs=True)]
        return {'recording':'first eight real short model invocations'}

    def sm_probe(self,out,bridge,ptx,reverse=False):
        out=Path(out);out.mkdir(exist_ok=False);runner=self.model_runner;model=runner.model
        for handle in self.sm_handles:handle.remove()
        self.sm_vhandle.remove()
        assert self.sm_kv is not None and self.sm_visual is not None and self.sm_calls
        def reset():
            for dst,src in zip(runner.kv_caches,self.sm_kv):dst.index_copy_(1,self.sm_blocks,src)
            torch.cuda.set_rng_state(self.sm_rng)
        active_stream=None;captures=[]
        def clear():
            nonlocal active_stream
            torch.cuda.synchronize()
            for backend in BACKENDS:
                backend.graph_pool=torch.cuda.graph_pool_handle()
                for entry in backend.concrete_size_entries.values():
                    entry.cudagraph=None;entry.output=None;entry.num_finished_warmup=0;entry.input_addresses=None
            active_stream=None
        def finish_partition():
            count=sum(e.cudagraph is not None for b in BACKENDS for e in b.concrete_size_entries.values())
            assert count>0,'native vLLM graphs were not exercised'
            captures.append(dict(stream=active_stream,piecewise_graphs=count));clear()
        original_graph=torch.cuda.graph
        def current_graph(*args,**kwargs):
            kwargs.setdefault('stream',torch.cuda.current_stream())
            return original_graph(*args,**kwargs)
        def language():
            nonlocal active_stream
            stream=torch.cuda.current_stream().cuda_stream
            if active_stream!=stream:clear();active_stream=stream
            values=[]
            # Keep vLLM's compiled pieces and native graph replay, changing only
            # the capture stream. Existing full-device graphs are discarded.
            with patch('torch.cuda.graph',current_graph):
                for row in self.sm_calls:
                    def copy_inputs(dst,src):
                        if isinstance(src,torch.Tensor):dst.copy_(src)
                        elif isinstance(src,dict):
                            for k,v in src.items():copy_inputs(dst[k],v)
                        elif isinstance(src,(tuple,list)):
                            for d,s in zip(dst,src):copy_inputs(d,s)
                    copy_inputs(row['live_args'],row['args']);copy_inputs(row['live_kwargs'],row['kwargs'])
                    with set_forward_context(row['metadata'],self.vllm_config,num_tokens=row['num_tokens']):
                        hidden=model(*row['live_args'],**row['live_kwargs'])
                        values.append(model.compute_logits(hidden[:row['actual']],None).argmax(-1))
            return values
        def vision():return model.visual(*self.sm_visual[0],**self.sm_visual[1])
        def state():return [k.index_select(1,self.sm_blocks) for k in runner.kv_caches]
        with torch.inference_mode():
            initial_stream=torch.cuda.Stream()
            # vLLM capture is an initialization pass: its returned buffers are
            # not inference outputs until the captured graphs have replayed.
            for _ in range(4):
                reset();torch.cuda.synchronize()
                with torch.cuda.stream(initial_stream):language()
                initial_stream.synchronize()
            reset();torch.cuda.synchronize()
            with torch.cuda.stream(initial_stream):reference=cpu(language())
            torch.cuda.synchronize()
            gate=dict(output=check([r['reference'] for r in self.sm_calls],reference),
                      kv=check(self.sm_state_reference,cpu(state())))
            save(out/'native_gate_details.json',dict(calls=[dict(actual=r['actual'],padded=r['num_tokens'],
                comparison=check(r['reference'],value),expected=r['reference'].tolist(),observed=value.tolist())
                for r,value in zip(self.sm_calls,reference)],
                kv_layers=[check(a,b) for a,b in zip(self.sm_state_reference,cpu(state()))]))
            save(out/'native_gate.json',gate)
            assert all(c['exact'] and c['finite'] for c in gate.values()),gate
            clear();del initial_stream
            run(language,vision,reset,state,out/'sm_pair',bridge,ptx,reverse,capture=(False,False),cleanup=finish_partition,warmups=4)
        save(out/'complete.json',dict(calls=len(self.sm_calls),actual_tokens=[r['actual'] for r in self.sm_calls],
            padded_tokens=[r['num_tokens'] for r in self.sm_calls],piecewise_backends=len(BACKENDS),
            visual_shape=list(self.sm_visual[0][0].shape),kv_blocks=len(self.sm_blocks),
            captures=captures,
            scope='real vLLM FP8/template/ngram recorded model invocations plus next-input vision; native piecewise graphs recaptured; no scheduler/acceptance replay'))
        return {'complete':True,'calls':len(self.sm_calls)}
