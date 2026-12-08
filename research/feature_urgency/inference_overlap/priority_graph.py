"""Retain PyTorch's capture pool; instantiate deterministic graphs with node priorities."""
import ctypes
from collections import Counter

import torch


def captured_handle(stream):
    driver=ctypes.CDLL('libcuda.so.1')
    status,ident,graph,count=ctypes.c_int(),ctypes.c_uint64(),ctypes.c_void_p(),ctypes.c_size_t()
    deps=ctypes.POINTER(ctypes.c_void_p)()
    assert driver.cuStreamGetCaptureInfo_v2(ctypes.c_void_p(stream.cuda_stream),ctypes.byref(status),
        ctypes.byref(ident),ctypes.byref(graph),ctypes.byref(deps),ctypes.byref(count))==0
    assert status.value==1
    return graph


class PriorityGraph:
    def __init__(self,owner,raw):
        self.owner=owner;self.driver=ctypes.CDLL('libcuda.so.1');self.executable=ctypes.c_void_p()
        count=ctypes.c_size_t()
        assert self.driver.cuGraphGetNodes(raw,None,ctypes.byref(count))==0
        nodes=(ctypes.c_void_p*count.value)()
        assert self.driver.cuGraphGetNodes(raw,nodes,ctypes.byref(count))==0
        priorities=Counter()
        for node in nodes:
            kind=ctypes.c_int()
            assert self.driver.cuGraphNodeGetType(ctypes.c_void_p(node),ctypes.byref(kind))==0
            if kind.value==0:
                value=(ctypes.c_byte*64)()
                assert self.driver.cuGraphKernelNodeGetAttribute(ctypes.c_void_p(node),8,ctypes.byref(value))==0
                priorities[ctypes.cast(value,ctypes.POINTER(ctypes.c_int))[0]]+=1
        self.priorities=dict(priorities)
        class Params(ctypes.Structure):
            _fields_=[('flags',ctypes.c_uint64),('upload',ctypes.c_void_p),('error',ctypes.c_void_p),('result',ctypes.c_int)]
        params=Params(8,None,None,0)
        assert self.driver.cuGraphInstantiateWithParams(ctypes.byref(self.executable),raw,ctypes.byref(params))==0
        flags=ctypes.c_uint64()
        ret=self.driver.cuGraphExecGetFlags(self.executable,ctypes.byref(flags))
        assert ret==0 and flags.value & 8, (ret,flags.value,self.priorities)

    def replay(self):
        # Only deterministic evaluation ops are captured; no random-state advancement is needed.
        assert self.driver.cuGraphLaunch(self.executable,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))==0

    def __del__(self):
        if self.executable.value: self.driver.cuGraphExecDestroy(self.executable)
