"""Read-only next-layer L2 prefetch, with explicit stream dependency edges."""
import ctypes as C
import hashlib
from pathlib import Path
import torch


class Prefetch:
    def __init__(self, ptx, kernel_name=b"prefetch_weights"):
        self.driver=C.CDLL('libcuda.so.1');self.module=C.c_void_p();self.kernel=C.c_void_p()
        self.driver.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.driver.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.driver.cuLaunchKernel.argtypes=[C.c_void_p]+[C.c_uint]*7+[C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]
        self.check(self.driver.cuModuleLoadData(C.byref(self.module),C.c_char_p(Path(ptx).read_bytes())))
        self.check(self.driver.cuModuleGetFunction(C.byref(self.kernel),self.module,kernel_name))
        self.sha256=hashlib.sha256(Path(ptx).read_bytes()).hexdigest()

    @staticmethod
    def check(code):
        if code:raise RuntimeError('prefetch CUDA driver error '+str(code))

    def __call__(self,tensor):
        assert tensor.is_cuda and tensor.is_contiguous()
        ptr=C.c_void_p(tensor.data_ptr());size=C.c_size_t(tensor.numel()*tensor.element_size())
        params=(C.c_void_p*2)(C.cast(C.byref(ptr),C.c_void_p),C.cast(C.byref(size),C.c_void_p))
        self.check(self.driver.cuLaunchKernel(self.kernel,32,1,1,128,1,1,0,
            C.c_void_p(torch.cuda.current_stream().cuda_stream),params,None))


class LayerPrefetch:
    def __init__(self,layers,ptx,mode='overlap',max_bytes=0):
        assert mode in ('serial','overlap')
        self.op=Prefetch(ptx);self.mode=mode;self.handles=[];self.stream=torch.cuda.Stream()
        self.events=[torch.cuda.Event() for _ in layers]
        self.weights=[]
        for layer in layers:
            tensors=[p.detach() for p in layer.parameters() if p.is_contiguous() and p.numel()*p.element_size()>=65536]
            # Optional budget selects whole tensors, never rounds beyond allocation.
            selected=[];used=0
            for p in tensors:
                size=p.numel()*p.element_size()
                if max_bytes and used+size>max_bytes:continue
                selected.append(p);used+=size
            self.weights.append(selected)
        self.bytes=[sum(p.numel()*p.element_size() for p in ps) for ps in self.weights]
        for i,layer in enumerate(layers):
            def before(module,args,index=i):
                if self.mode=='serial':
                    for weight in self.weights[index]:self.op(weight)
                else:
                    current=torch.cuda.current_stream()
                    if index:current.wait_event(self.events[index-1])
                    if index+1<len(self.weights):
                        self.stream.wait_stream(current)
                        with torch.cuda.stream(self.stream):
                            for weight in self.weights[index+1]:self.op(weight)
                            self.events[index].record()
            self.handles.append(layer.register_forward_pre_hook(before))

    def remove(self):
        for h in self.handles:h.remove()

    def identity(self):
        return dict(mode=self.mode,layer_weight_bytes=self.bytes,ptx_sha256=self.op.sha256,
                    semantics='read-only cache hints; next-layer prefetch joins before consumer; no arithmetic rewrite')
