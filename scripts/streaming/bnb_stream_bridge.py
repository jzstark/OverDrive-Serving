"""Process-local stream-aware launches for unmodified bnb 0.41 kernels."""
import ctypes
import hashlib
from pathlib import Path


def install(path):
    import bitsandbytes.functional as F
    import torch
    original=F.lib
    bridge=ctypes.CDLL(str(Path(path).resolve()))
    names=['cgemm_4bit_inference_naive_'+dtype for dtype in ('fp16','bf16','fp32')]
    names += ['cdequantize_blockwise_'+dtype+kind for dtype in ('fp16','bf16','fp32') for kind in ('','_nf4','_fp4')]
    class Library:
        def __getattr__(self,name):
            if name not in names:return getattr(original,name)
            fn=getattr(bridge,name)
            def call(*args):
                code=fn(*args,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
                if code:raise RuntimeError('stream-aware bnb launch failed: '+str(code))
            return call
    F.lib=Library()
    # Legacy get_ptr uses tensor.data, which Torch 2.2 rejects for some
    # inference tensors. data_ptr addresses the identical storage directly.
    F.get_ptr=lambda tensor: None if tensor is None else ctypes.c_void_p(tensor.data_ptr())
    return dict(library_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                symbols=names,scope='unchanged bnb 0.41 kernels; explicit current stream; direct storage pointer')
