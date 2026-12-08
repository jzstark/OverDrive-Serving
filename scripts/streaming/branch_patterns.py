"""Experimental fork/join patterns; explicit contracts, not arbitrary DAG extraction.

Only supported eval modules are recognized. Tensor operators, parameters and
precision stay unchanged. The shared execution primitive is model independent;
the Qwen adapter retains the installed attention implementation verbatim except
for its three independent projections. No production adapter is modified.
"""
import inspect
import textwrap
import types

import torch


VARIANTS = ('serial', 'lora', 'mlp', 'qkv', 'lora+mlp', 'lora+qkv',
            'mlp+qkv', 'lora+mlp+qkv')


def record_stream(value, stream):
    if torch.is_tensor(value):
        value.record_stream(stream)
    elif isinstance(value, (tuple, list)):
        for item in value:
            record_stream(item, stream)


def fork_join(left, right, side, inputs, retained=None):
    main = torch.cuda.current_stream()
    assert main != side
    side.wait_stream(main)
    record_stream(inputs, side)
    a = left()
    with torch.cuda.stream(side):
        b = right()
    main.wait_stream(side)
    record_stream(b, main)
    if retained is not None and torch.cuda.is_current_stream_capturing():
        retained.append((inputs,a,b))
    return a, b


def inventory(model):
    from peft.tuners.lora.layer import Linear
    from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP, Qwen2FlashAttention2
    found = []
    for name, module in model.named_modules():
        pattern = None
        if isinstance(module, Linear):
            if (not module.training and not module.merged and not module.disable_adapters
                    and len(module.active_adapters) == 1):
                adapter = module.active_adapters[0]
                if (not module.use_dora[adapter]
                        and module.base_layer.weight.dtype == torch.bfloat16
                        and module.lora_A[adapter].weight.dtype == torch.float32
                        and module.lora_B[adapter].weight.dtype == torch.float32):
                    pattern = 'lora'
        elif type(module) is Qwen2MLP and not module.training:
            pattern = 'mlp'
        elif type(module) is Qwen2FlashAttention2 and not module.training:
            pattern = 'qkv'
        if pattern:
            found.append(dict(path=name, pattern=pattern,
                              type=type(module).__module__+'.'+type(module).__name__))
    return found


class PatchList(list):
    """Keep stream and installed function owners alive with captured graphs."""


def patch(model, variant, side, retain_buffers=False):
    from simlingo_interference_probe import fused_add
    assert variant in VARIANTS, variant
    enabled = set(variant.split('+'))
    originals = PatchList()
    buffers = [] if retain_buffers else None
    originals.buffers = buffers
    # A nested LoRA branch must not use its enclosing branch's stream. Two
    # auxiliary lanes also avoid serializing the delta branches across lanes.
    delta_main, delta_side = torch.cuda.Stream(), torch.cuda.Stream()
    originals.owners = [side, delta_main, delta_side]
    for entry in inventory(model):
        kind = entry['pattern']
        if kind not in enabled:
            continue
        module = model.get_submodule(entry['path'])
        if kind == 'lora':
            adapter = module.active_adapters[0]
            def forward(self, x, _adapter=adapter):
                stream = delta_side if torch.cuda.current_stream() == side else delta_main
                def delta():
                    z = self.lora_dropout[_adapter](x.to(self.lora_A[_adapter].weight.dtype))
                    return self.lora_B[_adapter](self.lora_A[_adapter](z))
                base, change = fork_join(lambda: self.base_layer(x), delta, stream, x, buffers)
                return fused_add(base, change, self.scaling[_adapter])
        elif kind == 'mlp':
            def forward(self, x):
                gate, up = fork_join(lambda: self.act_fn(self.gate_proj(x)),
                                    lambda: self.up_proj(x), side, x, buffers)
                return self.down_proj(gate * up)
        else:
            # Retain rotary, mask, cache and FlashAttention semantics from the
            # actual installed source; fail closed if that source changes.
            native = type(module).forward
            source = textwrap.dedent(inspect.getsource(native))
            block = ('    query_states = self.q_proj(hidden_states)\n'
                     '    key_states = self.k_proj(hidden_states)\n'
                     '    value_states = self.v_proj(hidden_states)')
            assert source.count(block) == 1
            def projections(self, x):
                q, kv = fork_join(lambda: self.q_proj(x),
                                 lambda: (self.k_proj(x), self.v_proj(x)), side, x, buffers)
                return q, kv[0], kv[1]
            namespace = dict(native.__globals__, _overdrive_projections=projections)
            # Graph capture temporarily specializes the installed helper's
            # packed-input check. Follow its live module binding, as native
            # forward does, instead of freezing an obsolete copied binding.
            def flash(*args, _globals=native.__globals__, **kwargs):
                return _globals['_flash_attention_forward'](*args, **kwargs)
            namespace['_flash_attention_forward'] = flash
            source = source.replace(block, '    query_states, key_states, value_states = _overdrive_projections(self, hidden_states)')
            exec(compile(source, '<independent-qkv>', 'exec'), namespace)
            forward = namespace['forward']
        originals.append((module, module.forward))
        module.forward = types.MethodType(forward, module)
        originals.owners.append(module.forward)
    return originals
