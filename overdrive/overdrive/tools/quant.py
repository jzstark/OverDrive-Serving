"""4-bit weights (bitsandbytes NF4/FP4) and their hoisted scales."""
import torch
import bitsandbytes as bnb


def replace_linears(region, quant_type='nf4'):
    """Replace every fp16/bf16 Linear in `region` by a W4A16 Linear4bit of the same weights."""
    assert quant_type in ('nf4', 'fp4')
    for name, module in list(region.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        assert type(module) is torch.nn.Linear and module.weight.dtype in (torch.float16, torch.bfloat16)
        parent_name, _, leaf = name.rpartition('.')
        parent = region.get_submodule(parent_name) if parent_name else region
        replacement = bnb.nn.Linear4bit(module.in_features, module.out_features, bias=module.bias is not None,
                                        compute_dtype=module.weight.dtype, compress_statistics=True,
                                        quant_type=quant_type)
        replacement.weight = bnb.nn.Params4bit(module.weight.detach(), requires_grad=False, compress_statistics=True,
                                               quant_type=quant_type).cuda(module.weight.device)
        assert replacement.weight.quant_state is not None and replacement.weight.dtype == torch.uint8
        if module.bias is not None:
            replacement.bias = torch.nn.Parameter(module.bias.detach(), requires_grad=False)
        setattr(parent, leaf, replacement.to(module.weight.device).eval())
    torch.cuda.synchronize()


def hoist_scales(region):
    """Dequantize the immutable double-quantized scales once instead of on every call.

    Same dequantize_blockwise and offset addition as the per-call path of the legacy
    seven-field quant state; the weights stay packed.
    """
    for module in region.modules():
        if not isinstance(module, bnb.nn.Linear4bit):
            continue
        state = module.weight.quant_state
        assert isinstance(state, list) and len(state) == 7 and state[5] in ('nf4', 'fp4')
        if state[4] is None:
            continue
        offset, nested = state[4]
        scales = bnb.functional.dequantize_blockwise(state[0], nested)
        scales += offset
        assert scales.dtype == torch.float32
        updated = list(state)
        updated[0], updated[4] = scales, None
        module.weight.quant_state = updated
    torch.cuda.synchronize()
