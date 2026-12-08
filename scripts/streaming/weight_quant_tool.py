"""Existing bitsandbytes NF4 tool, applied to adapter-declared Linear regions."""
import time

import torch
import bitsandbytes as bnb


def replace_linears(region, quant_type="nf4", keep_last=0):
    assert quant_type in ("nf4","fp4")
    start = time.monotonic()
    inventory = []
    for name, module in list(region.named_modules()):
        if keep_last and name.split(".")[0].isdigit() and int(name.split(".")[0]) >= len(region)-keep_last:
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        assert type(module) is torch.nn.Linear and module.weight.dtype in (torch.float16,torch.bfloat16)
        parent_name, _, leaf = name.rpartition('.')
        parent = region.get_submodule(parent_name) if parent_name else region
        replacement = bnb.nn.Linear4bit(module.in_features, module.out_features,
            bias=module.bias is not None, compute_dtype=module.weight.dtype,
            compress_statistics=True, quant_type=quant_type)
        replacement.weight = bnb.nn.Params4bit(module.weight.detach(), requires_grad=False,
            compress_statistics=True, quant_type=quant_type).cuda(module.weight.device)
        assert replacement.weight.quant_state is not None and replacement.weight.dtype == torch.uint8
        if module.bias is not None:
            replacement.bias = torch.nn.Parameter(module.bias.detach(), requires_grad=False)
        replacement = replacement.to(module.weight.device).eval()
        setattr(parent, leaf, replacement)
        inventory.append(dict(name=name, shape=[module.out_features,module.in_features],
            source_bytes=module.weight.numel()*module.weight.element_size(),
            packed_bytes=replacement.weight.numel()*replacement.weight.element_size(),
            packed_dtype=str(replacement.weight.dtype), blocksize=replacement.weight.blocksize,
            quant_type=replacement.weight.quant_type,
            compress_statistics=replacement.weight.compress_statistics))
    torch.cuda.synchronize()
    return dict(modules=inventory, conversion_s=time.monotonic()-start,
        scope='adapter-declared Linear region; '+quant_type+' W4A16; metadata excluded from packed_bytes', keep_last=keep_last)


def synthetic():
    torch.manual_seed(3010)
    region = torch.nn.Sequential(torch.nn.Linear(256, 128, bias=True)).half().cuda().eval()
    x = torch.randn(1, 256, device='cuda', dtype=torch.float16)
    with torch.inference_mode():
        original = region(x)
        identity = replace_linears(region)
        rng = torch.cuda.get_rng_state().clone()
        actual = region(x)
        reconstructed = bnb.functional.dequantize_4bit(region[0].weight.data, region[0].weight.quant_state)
        expected = torch.nn.functional.linear(x, reconstructed, region[0].bias)
        torch.testing.assert_close(actual, expected, rtol=.01, atol=.01)
        assert torch.equal(actual, region(x)) and torch.equal(rng, torch.cuda.get_rng_state())
        assert torch.isfinite(actual).all()
        return dict(identity=identity, max_abs_vs_original=float((actual-original).abs().max()),
            max_abs_vs_dequantized=float((actual-expected).abs().max()), rng_unchanged=True,
            repeat_exact=True, torch=torch.__version__, cuda=torch.version.cuda)
