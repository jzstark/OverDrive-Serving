"""Experimental packed base projections and merged-copy baselines, no weight mutation."""
import inspect
import textwrap
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from branch_patterns import PatchList, fork_join, patch as branch_patch


VARIANTS = ('serial','branch','packed_mlp','packed_qkv','packed','packed_lora','merged','merged_packed')


@triton.jit
def strided_add(BASE, DELTA, OUT, COUNT: tl.constexpr, WIDTH: tl.constexpr,
                STRIDE: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    b = tl.load(BASE+(i//WIDTH)*STRIDE+i%WIDTH,i<COUNT,other=0).to(tl.float32)
    d = tl.load(DELTA+i,i<COUNT,other=0)
    value = b + d*SCALE
    tl.store(OUT+i,value,i<COUNT)


def combine(base, delta, scale):
    assert base.shape==delta.shape and delta.is_contiguous()
    assert base.dtype==torch.bfloat16 and delta.dtype==torch.float32 and base.stride(-1)==1
    out = torch.empty(delta.shape,device=base.device,dtype=base.dtype)
    strided_add[(triton.cdiv(delta.numel(),256),)](base,delta,out,delta.numel(),
        base.shape[-1],base.stride(-2),scale,256,enable_fp_fusion=False)
    return out


class Packed:
    def __init__(self, layers, merged, side=None):
        self.layers, self.side, self.merged = layers, side, merged
        self.adapters = []
        weights = []
        for layer in layers:
            assert not layer.training and not layer.merged and not layer.disable_adapters
            assert len(layer.active_adapters)==1
            a = layer.active_adapters[0]
            assert not layer.use_dora[a] and not layer.fan_in_fan_out
            assert layer.base_layer.weight.dtype==torch.bfloat16
            assert layer.lora_A[a].weight.dtype==layer.lora_B[a].weight.dtype==torch.float32
            self.adapters.append(a)
            w = layer.base_layer.weight
            weights.append((w+layer.get_delta_weight(a)).to(w.dtype) if merged else w)
        self.widths = [w.shape[0] for w in weights]
        self.weight = torch.cat(weights,dim=0).contiguous()
        biases = [l.base_layer.bias for l in layers]
        assert all(b is None for b in biases) or all(b is not None for b in biases)
        self.bias = None if biases[0] is None else torch.cat(biases).contiguous()

    def __call__(self, x):
        if self.merged:
            return F.linear(x,self.weight,self.bias).split(self.widths,dim=-1)
        def base():
            return F.linear(x,self.weight,self.bias)
        def changes():
            z = x.float()
            return tuple(l.lora_B[a](l.lora_A[a](l.lora_dropout[a](z))) for l,a in zip(self.layers,self.adapters))
        if self.side is None:
            b,d = base(),changes()
        else:
            b,d = fork_join(base,changes,self.side,x)
        return tuple(combine(v,c,l.scaling[a]) for v,c,l,a in
                     zip(b.split(self.widths,dim=-1),d,self.layers,self.adapters))


def install(model, variant, side):
    assert variant in VARIANTS
    if variant=='branch':
        return branch_patch(model,'lora+mlp+qkv',side,retain_buffers=True)
    originals = PatchList()
    originals.owners = []
    originals.buffers = []
    if variant=='serial':
        return originals
    from peft.tuners.lora.layer import Linear
    from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP, Qwen2FlashAttention2
    merged = variant.startswith('merged')
    packed_layers = set()
    if variant=='merged_packed':
        for layer in model.language_model.modules():
            if type(layer) is Qwen2MLP:
                packed_layers.update([layer.gate_proj,layer.up_proj])
            elif type(layer) is Qwen2FlashAttention2:
                packed_layers.update([layer.q_proj,layer.k_proj,layer.v_proj])
    if merged:
        for layer in model.language_model.modules():
            if not isinstance(layer,Linear) or layer in packed_layers:
                continue
            assert len(layer.active_adapters)==1 and not layer.training and not layer.merged
            a = layer.active_adapters[0]
            assert not layer.use_dora[a] and not layer.fan_in_fan_out
            w = (layer.base_layer.weight+layer.get_delta_weight(a)).to(layer.base_layer.weight.dtype)
            originals.owners.append(w)
            originals.append((layer,layer.forward))
            def forward(self,x,_w=w):
                return F.linear(x,_w,self.base_layer.bias)
            layer.forward = types.MethodType(forward,layer)
    elif variant=='packed_lora':
        # Remaining o/down projections still have independent base/delta work.
        child = branch_patch(model,'lora',side,retain_buffers=True)
        originals.extend(child)
        originals.owners.append(child)
    do_mlp = variant in ('packed_mlp','packed','packed_lora','merged_packed')
    do_qkv = variant in ('packed_qkv','packed','packed_lora','merged_packed')
    for layer in model.language_model.modules():
        if do_mlp and type(layer) is Qwen2MLP:
            packed = Packed([layer.gate_proj,layer.up_proj],merged,side if variant=='packed_lora' else None)
            def forward(self,x,_packed=packed):
                gate,up = _packed(x)
                return self.down_proj(self.act_fn(gate)*up)
        elif do_qkv and type(layer) is Qwen2FlashAttention2:
            packed = Packed([layer.q_proj,layer.k_proj,layer.v_proj],merged,side if variant=='packed_lora' else None)
            native = type(layer).forward
            source = textwrap.dedent(inspect.getsource(native))
            block = ('    query_states = self.q_proj(hidden_states)\n'
                     '    key_states = self.k_proj(hidden_states)\n'
                     '    value_states = self.v_proj(hidden_states)')
            assert source.count(block)==1
            namespace = dict(native.__globals__,_packed=packed)
            def flash(*args,_globals=native.__globals__,**kwargs):
                return _globals['_flash_attention_forward'](*args,**kwargs)
            namespace['_flash_attention_forward'] = flash
            source = source.replace(block,'    query_states, key_states, value_states = _packed(hidden_states)')
            exec(compile(source,'<packed-qkv>','exec'),namespace)
            forward = namespace['forward']
        else:
            continue
        originals.owners.append(packed)
        originals.append((layer,layer.forward))
        layer.forward = types.MethodType(forward,layer)
    return originals


def restore(originals):
    for layer,fn in reversed(originals):
        layer.forward = fn


def synthetic():
    from peft.tuners.lora.layer import Linear
    checks = []
    torch.manual_seed(12)
    side = torch.cuda.Stream()
    for bias,widths in [(False,[64,64]),(True,[64,16,16])]:
        layers = [Linear(torch.nn.Linear(32,w,bias=bias,device='cuda',dtype=torch.bfloat16),
                         'default',r=4,lora_alpha=8,lora_dropout=0).eval() for w in widths]
        for l in layers:
            l.lora_A['default'].float(); l.lora_B['default'].float()
            torch.nn.init.normal_(l.lora_B['default'].weight,std=.05)
        x = torch.randn(1,13,32,device='cuda',dtype=torch.bfloat16)*.1
        ref = tuple(l(x) for l in layers)
        serial,parallel = Packed(layers,False),Packed(layers,False,side)
        torch.cuda.synchronize()
        a,b = serial(x),parallel(x)
        torch.cuda.synchronize()
        assert all(torch.equal(u,v) for u,v in zip(a,b))
        assert all(torch.allclose(u.float(),v.float(),atol=.002,rtol=.02) for u,v in zip(ref,a))
        checks.append(dict(bias=bias,widths=widths,packed_parallel_exact=True,
                           reference_max_abs=max(float((u.float()-v.float()).abs().max()) for u,v in zip(ref,a))))
    # Check strided epilogue against the original separate mul/add/cast.
    base = torch.randn(1,13,160,device='cuda',dtype=torch.bfloat16)
    for width,offset in [(64,0),(16,64),(80,80)]:
        b = base[...,offset:offset+width]
        d = torch.randn(b.shape,device='cuda',dtype=torch.float32)
        assert torch.equal(combine(b,d,2.),(b+d*2.).to(b.dtype))
    return checks
