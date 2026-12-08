"""Hoist immutable double-quantized scales in legacy bitsandbytes NF4.

Same dequantize_blockwise and offset addition as the original per-call path.
Quantized weights remain packed. Weight updates invalidate this candidate.
"""
import time
import torch
import bitsandbytes as bnb


def install(region):
    started=time.monotonic()
    records=[]
    for name,module in region.named_modules():
        if not isinstance(module,bnb.nn.Linear4bit):continue
        state=module.weight.quant_state
        assert isinstance(state,list) and len(state)==7 and state[5] in ('nf4','fp4')
        if state[4] is None:continue
        offset,nested=state[4]
        scales=bnb.functional.dequantize_blockwise(state[0],nested)
        scales+=offset
        assert scales.dtype==torch.float32
        updated=list(state);updated[0]=scales;updated[4]=None
        module.weight.quant_state=updated
        records.append(dict(name=name,expanded_bytes=scales.numel()*scales.element_size(),
                            compressed_scale_bytes=state[0].numel()*state[0].element_size()))
    torch.cuda.synchronize()
    return dict(modules=records,build_s=time.monotonic()-started,
                condition='immutable quantized weights/scales; legacy seven-field NF4 state')
