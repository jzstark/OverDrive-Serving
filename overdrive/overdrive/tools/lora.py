"""Rewrites of a PEFT-LoRA Qwen2 language model and an InternViT encoder that keep outputs exact.

* `install_lora`     -- each LoRA Linear adds its scaled fp32 delta to the bf16 base in one kernel;
* `install_packed`   -- gate/up and q/k/v base projections run as one GEMM each, deltas per adapter;
* `install_position` -- the vision position embedding is interpolated once per image size.

The fused epilogues compute (base + delta * scale) in fp32 and round once, as the
separate PyTorch ops do.
"""
import inspect
import textwrap
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _epilogue(BASE, DELTA, OUT, COUNT: tl.constexpr, WIDTH: tl.constexpr, STRIDE: tl.constexpr,
              SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(BASE + (i // WIDTH) * STRIDE + i % WIDTH, i < COUNT, other=0).to(tl.float32)
    delta = tl.load(DELTA + i, i < COUNT, other=0)
    scaled = delta * SCALE
    value = base + scaled
    tl.store(OUT + i, value, i < COUNT)


def combine(base, delta, scale):
    """(base + delta * scale) in base's dtype; base may be a column slice of a packed output."""
    assert base.shape == delta.shape and delta.is_contiguous()
    assert base.dtype == torch.bfloat16 and delta.dtype == torch.float32 and base.stride(-1) == 1
    out = torch.empty(delta.shape, device=base.device, dtype=base.dtype)
    _epilogue[(triton.cdiv(delta.numel(), 256),)](base, delta, out, delta.numel(), base.shape[-1], base.stride(-2),
                                                  scale, 256, enable_fp_fusion=False)
    return out


def _adapter(layer):
    assert not layer.training and not layer.disable_adapters and not layer.merged
    assert len(layer.active_adapters) == 1
    a = layer.active_adapters[0]
    assert not layer.use_dora[a] and not layer.fan_in_fan_out
    assert layer.base_layer.weight.dtype == torch.bfloat16
    assert layer.lora_A[a].weight.dtype == layer.lora_B[a].weight.dtype == torch.float32
    return a


def _delta(layer, a, x):
    return layer.lora_B[a](layer.lora_A[a](layer.lora_dropout[a](x.to(layer.lora_A[a].weight.dtype))))


def install_lora(model):
    from peft.tuners.lora.layer import Linear
    layers = [m for m in model.language_model.modules() if isinstance(m, Linear)]
    assert layers
    for layer in layers:
        def forward(self, x, *args, _a=_adapter(layer), **kwargs):
            assert not args and not kwargs
            return combine(self.base_layer(x).contiguous(), _delta(self, _a, x), self.scaling[_a])
        layer.forward = types.MethodType(forward, layer)


class Packed:
    """Several LoRA Linears that read the same input: one base GEMM, then each delta."""

    def __init__(self, layers):
        self.layers = layers
        self.adapters = [_adapter(layer) for layer in layers]
        self.widths = [layer.base_layer.weight.shape[0] for layer in layers]
        self.weight = torch.cat([layer.base_layer.weight for layer in layers], dim=0).contiguous()
        biases = [layer.base_layer.bias for layer in layers]
        assert all(b is None for b in biases) or all(b is not None for b in biases)
        self.bias = None if biases[0] is None else torch.cat(biases).contiguous()

    def __call__(self, x):
        base = F.linear(x, self.weight, self.bias)
        z = x.float()
        deltas = [layer.lora_B[a](layer.lora_A[a](layer.lora_dropout[a](z))) for layer, a in
                  zip(self.layers, self.adapters)]
        return tuple(combine(v, d, layer.scaling[a]) for v, d, layer, a in
                     zip(base.split(self.widths, dim=-1), deltas, self.layers, self.adapters))


def install_packed(model):
    """Returns the packed weights, which the caller keeps alive with any captured graph."""
    from transformers.models.qwen2.modeling_qwen2 import Qwen2FlashAttention2, Qwen2MLP
    owners = []
    for layer in model.language_model.modules():
        if type(layer) is Qwen2MLP:
            packed = Packed([layer.gate_proj, layer.up_proj])

            def forward(self, x, _packed=packed):
                gate, up = _packed(x)
                return self.down_proj(self.act_fn(gate) * up)
        elif type(layer) is Qwen2FlashAttention2:
            packed = Packed([layer.q_proj, layer.k_proj, layer.v_proj])
            forward = _packed_attention(type(layer).forward, packed)
        else:
            continue
        owners.append(packed)
        layer.forward = types.MethodType(forward, layer)
    return owners


def _packed_attention(native, packed):
    """The released attention forward with its three projections replaced by one packed call."""
    source = textwrap.dedent(inspect.getsource(native))
    block = ('    query_states = self.q_proj(hidden_states)\n'
             '    key_states = self.k_proj(hidden_states)\n'
             '    value_states = self.v_proj(hidden_states)')
    assert source.count(block) == 1
    namespace = dict(native.__globals__, _packed=packed)

    def flash(*args, _globals=native.__globals__, **kwargs):   # resolve a patched helper at call time
        return _globals['_flash_attention_forward'](*args, **kwargs)
    namespace['_flash_attention_forward'] = flash
    source = source.replace(block, '    query_states, key_states, value_states = _packed(hidden_states)')
    exec(compile(source, '<packed-qkv>', 'exec'), namespace)
    return namespace['forward']


def install_position(model):
    emb = model.vision_model.image_encoder.model.vision_model.embeddings
    original = emb._get_pos_embed
    cache = {}

    def cached(self, pos_embed, h, w):
        key = (h, w, pos_embed.dtype, pos_embed.device)
        if key not in cache:
            cache[key] = original(pos_embed, h, w)
        return cache[key]
    emb._get_pos_embed = types.MethodType(cached, emb)
