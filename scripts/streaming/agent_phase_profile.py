"""Separate diagnostic pass: inclusive CPU wall and CUDA intervals per boundary."""
import functools
import time
import torch


class PhaseProfile:
    def __init__(self):
        self.enabled=False;self.records=[]

    def wrap(self, obj, name, label, cuda=True):
        original=getattr(obj,name)
        @functools.wraps(original)
        def observed(*args,**kwargs):
            if not self.enabled:return original(*args,**kwargs)
            key=label(args,kwargs) if callable(label) else label
            begin,end=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) if cuda else (None,None)
            if begin is not None:begin.record()
            start=time.monotonic_ns();value=original(*args,**kwargs);wall=time.monotonic_ns()-start
            if end is not None:end.record()
            self.records.append((key,wall,begin,end))
            return value
        setattr(obj,name,observed)

    def result(self):
        torch.cuda.synchronize();result={}
        for label,wall,begin,end in self.records:
            entry=result.setdefault(label,dict(calls=0,host_wall_ms=0.,cuda_interval_ms=0.))
            entry['calls']+=1;entry['host_wall_ms']+=wall/1e6
            if begin is not None:entry['cuda_interval_ms']+=begin.elapsed_time(end)
        return dict(stages=result,scope='separate diagnostic pass; inclusive intervals may overlap; host wall includes synchronous waits')
