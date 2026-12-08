"""Real-weight MLP producer/consumer probe, separate from whole-model claims."""
import ctypes as C
import hashlib
import statistics
import torch
import json
def save(path,value):path.write_text(json.dumps(value,indent=2))


class Kernel:
    def __init__(self,lib,mlp,producers=0,tile=512):
        self.lib=C.CDLL(str(lib));self.fn=self.lib.launch_mlp
        self.fn.argtypes=[C.c_void_p]*7+[C.c_int]*5+[C.c_void_p]
        self.n=mlp.gate_proj.in_features;self.h=mlp.gate_proj.out_features
        self.weights=[m.weight for m in (mlp.gate_proj,mlp.up_proj,mlp.down_proj)]
        assert all(w.dtype==torch.float16 and w.is_contiguous() for w in self.weights)
        self.tmp=torch.empty(self.h,device='cuda',dtype=torch.float16)
        self.y=torch.empty((1,1,self.n),device='cuda',dtype=torch.float16)
        self.ready=torch.empty((self.h+tile-1)//tile,device='cuda',dtype=torch.int32)
        self.producers,self.tile=producers,tile
        assert self.lib.capacity(bool(producers))>=1
        self.blocks=torch.cuda.get_device_properties(0).multi_processor_count
        assert 0<=producers<self.blocks
    def __call__(self,x):
        ptrs=[C.c_void_p(t.data_ptr()) for t in [x]+self.weights+[self.tmp,self.y,self.ready]]
        code=self.fn(*ptrs,self.n,self.h,self.tile,self.producers,self.blocks,C.c_void_p(torch.cuda.current_stream().cuda_stream))
        if code:raise RuntimeError('cooperative launch '+str(code))
        return self.y


def run(mlp,lib,out):
    torch.manual_seed(903)
    kernels={'persistent_barrier':Kernel(lib,mlp)}
    kernels.update({'tile_'+str(p):Kernel(lib,mlp,p) for p in (32,64,96)})
    checks=[]
    for i in range(3):
        x=torch.randn((1,1,mlp.gate_proj.in_features),device='cuda',dtype=torch.float16)
        reference=mlp(x)
        for name,fn in kernels.items():
            got=fn(x).clone();torch.cuda.synchronize()
            checks.append(dict(name=name,input=i,finite=bool(torch.isfinite(got).all()),
                max_abs=float((got-reference).abs().max()),rms=float((got.float()-reference.float()).square().mean().sqrt()),
                exact=bool(torch.equal(got,reference)),close=bool(torch.allclose(got,reference,rtol=.03,atol=.02))))
    save(out/'mlp_checks.json',checks)
    assert all(c['finite'] and c['close'] for c in checks)
    rows=[];fns={'native':mlp,**kernels};graphs={}
    for name,fn in fns.items():
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):fn(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):y=fn(x)
        graphs[name]=(graph,y)
    for repeat in range(6):
        names=list(fns) if repeat%2==0 else list(reversed(fns))
        for name in names:
            g,y=graphs[name];a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(50):g.replay()
            b.record();b.synchronize()
            rows.append(dict(name=name,repeat=repeat,ms=a.elapsed_time(b)/50))
    save(out/'mlp_timings.json',rows)
    save(out/'mlp_identity.json',dict(n=kernels['persistent_barrier'].n,h=kernels['persistent_barrier'].h,
        library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        weight_sha256=[hashlib.sha256(w.detach().cpu().numpy().tobytes()).hexdigest() for w in kernels['persistent_barrier'].weights],
        scope='first real SafeAuto MLP weights, three synthetic hidden inputs; Graph baseline; not full request',
        protocol='cooperative resident blocks; tile-ready atomic publication and global visibility; numeric candidate'))
