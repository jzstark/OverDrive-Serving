"""CUDA Graph write-value node with explicit capture dependencies (CUDA 12.3 ABI)."""
import ctypes as C

import torch


def capture_handle():
    d = C.CDLL('libcuda.so.1')
    status, ident, graph, count = C.c_int(), C.c_uint64(), C.c_void_p(), C.c_size_t()
    deps = C.POINTER(C.c_void_p)()
    assert d.cuStreamGetCaptureInfo_v2(C.c_void_p(torch.cuda.current_stream().cuda_stream), C.byref(status), C.byref(ident), C.byref(graph), C.byref(deps), C.byref(count)) == 0
    assert status.value == 1
    return graph


class DeterministicGraph:
    """Keep the PyTorch pool; bypass replay's unused RNG fills for eval-only ops."""
    def __init__(self, owner, raw):
        self.owner = owner
        self.driver = C.CDLL('libcuda.so.1')
        self.executable = C.c_void_p()
        assert self.driver.cuGraphInstantiateWithFlags(C.byref(self.executable), raw, C.c_uint64(0)) == 0

    def replay(self):
        assert self.driver.cuGraphLaunch(self.executable, C.c_void_p(torch.cuda.current_stream().cuda_stream)) == 0

    def __del__(self):
        if self.executable.value:
            self.driver.cuGraphExecDestroy(self.executable)


class Write(C.Structure):
    _fields_ = [('operation', C.c_int), ('address', C.c_uint64),
                ('value', C.c_uint64), ('flags', C.c_uint), ('alias', C.c_uint64)]


class Op(C.Union):
    _fields_ = [('write', Write), ('pad', C.c_uint64 * 6)]


class Params(C.Structure):
    _fields_ = [('ctx', C.c_void_p), ('count', C.c_uint),
                ('ops', C.POINTER(Op)), ('flags', C.c_uint)]


class GraphSignal:
    def __init__(self):
        self.driver = C.CDLL('libcuda.so.1')
        self.retained = []

    def wait(self, event):
        """Explicit CUDA-visible dependency on a record node in a launched graph."""
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        status, ident, graph, count = C.c_int(), C.c_uint64(), C.c_void_p(), C.c_size_t()
        deps, node = C.POINTER(C.c_void_p)(), C.c_void_p()
        d = self.driver
        assert d.cuStreamGetCaptureInfo_v2(stream, C.byref(status), C.byref(ident), C.byref(graph), C.byref(deps), C.byref(count)) == 0
        assert status.value == 1
        assert d.cuGraphAddEventWaitNode(C.byref(node), graph, deps, count, event.event) == 0
        assert d.cuStreamUpdateCaptureDependencies(stream, C.byref(node), C.c_size_t(1), C.c_uint(1)) == 0
        self.retained.append(event)

    def write(self, tensor, index, value):
        assert tensor.dtype == torch.int32 and tensor.is_cuda and tensor.is_contiguous()
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        pointer = tensor.data_ptr() + 4 * index
        if not torch.cuda.is_current_stream_capturing():
            ret = self.driver.cuStreamWriteValue32_v2(stream, C.c_uint64(pointer), C.c_uint(value), C.c_uint(0))
            assert ret == 0, ('cuStreamWriteValue32_v2', ret)
            return
        status, ident, graph, count = C.c_int(), C.c_uint64(), C.c_void_p(), C.c_size_t()
        deps = C.POINTER(C.c_void_p)()
        d = self.driver
        assert d.cuStreamGetCaptureInfo_v2(stream, C.byref(status), C.byref(ident), C.byref(graph), C.byref(deps), C.byref(count)) == 0
        assert status.value == 1
        context, node = C.c_void_p(), C.c_void_p()
        assert d.cuCtxGetCurrent(C.byref(context)) == 0
        ops = (Op * 1)()
        ops[0].write = Write(2, pointer, value, 0, 0)
        params = Params(context, 1, ops, 0)
        ret = d.cuGraphAddBatchMemOpNode(C.byref(node), graph, deps, count, C.byref(params))
        assert ret == 0, ('cuGraphAddBatchMemOpNode', ret)
        assert d.cuStreamUpdateCaptureDependencies(stream, C.byref(node), C.c_size_t(1), C.c_uint(1)) == 0
        self.retained.append((tensor, ops, params))


if __name__ == '__main__':
    x = torch.zeros(2, device='cuda', dtype=torch.int32)
    stream = torch.cuda.Stream()
    signal = GraphSignal()
    with torch.cuda.stream(stream):
        signal.write(x, 0, 11)
    stream.synchronize()
    assert x.tolist() == [11, 0]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        signal.write(x, 0, 7)
        y = x + 3
        signal.write(x, 1, 19)
    for _ in range(100):
        x.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert x.tolist() == [7, 19] and y.tolist() == [10, 3]
    print('PASS: stream write + graph memory node + dependent read, 100 replays')
