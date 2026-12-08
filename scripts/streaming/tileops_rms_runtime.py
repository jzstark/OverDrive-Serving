"""CUDA-driver adapter for an unchanged TileOPs-exported FP16 RMSNorm kernel.

The source/launch ABI is checked at export. No TileLang/PyTorch upgrade is
required in the model process. This is a numeric candidate, not HF-exact RMSNorm.
"""
import ctypes as C
import hashlib
from pathlib import Path
import types

import torch


class ExportedRMS:
    def __init__(self, ptx):
        self.ptx = Path(ptx)
        self.driver = C.CDLL('libcuda.so.1')
        self.module, self.kernel = C.c_void_p(), C.c_void_p()
        self.driver.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
        self.driver.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
        self.driver.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint]*7 + [C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]
        self.check(self.driver.cuModuleLoadData(C.byref(self.module), C.c_char_p(self.ptx.read_bytes())))
        self.check(self.driver.cuModuleGetFunction(C.byref(self.kernel), self.module, b'main_kernel'))
        self.single_module, self.single_kernel = C.c_void_p(), C.c_void_p()
        self.check(self.driver.cuModuleLoadData(C.byref(self.single_module), C.c_char_p(self.ptx.with_name('rms.ptx').read_bytes())))
        self.check(self.driver.cuModuleGetFunction(C.byref(self.single_kernel), self.single_module, b'main_kernel'))
        self.small_module, self.small_kernel = C.c_void_p(), C.c_void_p()
        self.check(self.driver.cuModuleLoadData(C.byref(self.small_module), C.c_char_p(self.ptx.with_name('rms_small.ptx').read_bytes())))
        self.check(self.driver.cuModuleGetFunction(C.byref(self.small_kernel), self.small_module, b'main_kernel'))
        assert torch.cuda.get_device_properties(0).multi_processor_count == 128

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f'TileOPs exported CUDA kernel error {code}')

    def __call__(self, x, w):
        assert x.is_cuda and x.dtype == torch.float16 and x.shape[-1] == 4096
        assert x.is_contiguous() and w.is_contiguous() and w.dtype == x.dtype and w.numel() == 4096
        y = torch.empty_like(x)
        pointers = [C.c_void_p(t.data_ptr()) for t in (w,x,y)]
        params = (C.c_void_p*3)(*[C.cast(C.byref(p),C.c_void_p) for p in pointers])
        rows = x.numel()//4096
        kernel, shared = (self.single_kernel,512) if rows == 1 else (self.kernel,8704)
        if 1 < rows <= 128:
            kernel, shared = self.small_kernel,512
        self.check(self.driver.cuLaunchKernel(kernel, rows,1,1,128,1,1,shared,
            C.c_void_p(torch.cuda.current_stream().cuda_stream), params,None))
        return y


def install(model, ptx):
    op = ExportedRMS(ptx)
    norms = [m for m in model.get_model().modules() if type(m).__name__ == 'LlamaRMSNorm']
    for module in norms:
        assert module.weight.numel() == 4096 and module.variance_epsilon == 1e-5
        original = module.forward
        def forward(self, x, _original=original):
            if x.dtype == torch.float16 and x.is_contiguous():
                return op(x, self.weight)
            return _original(x)
        module.forward = types.MethodType(forward,module)
    return dict(backend='unmodified TileOPs generated PTX through CUDA driver',
                modules=len(norms),ptx_sha256=hashlib.sha256(Path(ptx).read_bytes()).hexdigest(),
                contract='numeric; original HF has an additional intermediate FP16 cast')
