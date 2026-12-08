"""Bounded legacy Llama decoder-body graph with request-local static KV.

Prefill stays upstream. Original prefill caches remain owned by prefix reuse;
decode copies them into scratch storage and only returns views of valid slots.
The LM head, sampling and EOS handling remain in the caller.
"""
import math
import types
import torch
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


class StaticDecode:
    def __init__(self, body, graph=False, capacity=2048, valid_length=False):
        self.body, self.original = body, body.forward
        self.graph_mode, self.capacity = graph, capacity
        self.active = False
        self.graph = None
        self.valid_length = valid_length
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle() if graph else None
        self.stats = dict(prefills=0,decode=0,resets=0,fallbacks=0,captures=0)
        weight = body.embed_tokens.weight
        self.ids = torch.zeros((1,1),device=weight.device,dtype=torch.long)
        self.position = torch.zeros((1,1),device=weight.device,dtype=torch.long)
        self.slots = torch.arange(capacity,device=weight.device).view(1,1,1,-1)
        self.mask = torch.zeros((1,1,1,capacity),device=weight.device,dtype=weight.dtype)
        self.cache = []
        for layer in body.layers:
            a = layer.self_attn
            assert a.pretraining_tp == 1
            shape=(1,a.num_key_value_heads,capacity,a.head_dim)
            self.cache.append(tuple(torch.zeros(shape,device=weight.device,dtype=weight.dtype) for _ in range(2)))
            a.rotary_emb(self.cache[-1][1],seq_len=capacity)
            original = a.forward
            index=len(self.cache)-1
            def attention(module, hidden_states, attention_mask=None, position_ids=None,
                          past_key_value=None, output_attentions=False,use_cache=False,
                          _original=original,_index=index):
                if not self.active:
                    return _original(hidden_states,attention_mask,position_ids,past_key_value,output_attentions,use_cache)
                q=module.q_proj(hidden_states).view(1,1,module.num_heads,module.head_dim).transpose(1,2)
                k=module.k_proj(hidden_states).view(1,1,module.num_key_value_heads,module.head_dim).transpose(1,2)
                v=module.v_proj(hidden_states).view(1,1,module.num_key_value_heads,module.head_dim).transpose(1,2)
                cos,sin=module.rotary_emb(v,seq_len=self.capacity)
                q,k=apply_rotary_pos_emb(q,k,cos,sin,self.position)
                kc,vc=self.cache[_index]
                kc.index_copy_(2,self.position.view(-1),k)
                vc.index_copy_(2,self.position.view(-1),v)
                mask=self.mask
                if self.valid_length:
                    kc=kc[:,:,:self.length].contiguous()
                    vc=vc[:,:,:self.length].contiguous()
                    mask=mask[:,:,:,:self.length].contiguous()
                scores=torch.matmul(q,repeat_kv(kc,module.num_key_value_groups).transpose(2,3))/math.sqrt(module.head_dim)
                probs=torch.softmax(scores+mask,dim=-1,dtype=torch.float32).to(q.dtype)
                result=torch.matmul(probs,repeat_kv(vc,module.num_key_value_groups)).transpose(1,2).contiguous().reshape(1,1,module.hidden_size)
                return module.o_proj(result),None,None
            a.forward=types.MethodType(attention,a)

    def compute(self):
        hidden=self.body.embed_tokens(self.ids)
        for layer in self.body.layers:
            hidden=layer(hidden,attention_mask=self.mask,position_ids=self.position,
                         output_attentions=False,use_cache=False)[0]
        return self.body.norm(hidden)

    def __call__(self, *args, **kwargs):
        assert not args
        past=kwargs.get('past_key_values')
        ids=kwargs.get('input_ids')
        if ids is None or ids.shape!=(1,1) or past is None:
            self.stats['prefills']+=1
            return self.original(**kwargs)
        length=past[0][0].shape[2]
        if length>=self.capacity:
            self.stats['fallbacks']+=1
            return self.original(**kwargs)
        assert not kwargs.get('output_attentions') and not kwargs.get('output_hidden_states')
        assert kwargs.get('return_dict') and kwargs.get('use_cache')
        if past[0][0].data_ptr()!=self.cache[0][0].data_ptr():
            for old,new in zip(past,self.cache):
                for source,target in zip(old,new):
                    target.zero_()
                    target[:,:,:length].copy_(source)
            self.stats['resets']+=1
        self.ids.copy_(ids)
        self.length=length+1
        self.position.fill_(length)
        self.mask.copy_(torch.where(self.slots<=self.position.view(1,1,1,1),0.,torch.finfo(self.mask.dtype).min))
        self.active=True
        try:
            key=self.length if self.valid_length else 0
            self.graph,self.output=self.graphs.get(key,(None,None))
            if self.graph_mode and self.graph is None:
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):self.compute()
                torch.cuda.current_stream().wait_stream(stream)
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,pool=self.pool):self.output=self.compute()
                self.graphs[key]=(self.graph,self.output)
                self.stats['captures']+=1
            if self.graph_mode:
                self.graph.replay()
                hidden=self.output
            else:
                hidden=self.compute()
        finally:
            self.active=False
        self.stats['decode']+=1
        valid=tuple(tuple(t[:,:,:length+1] for t in layer) for layer in self.cache)
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=valid)
