"""Finite prefix submission and timing, using the existing two-bank ownership model."""
import statistics
import time
import torch
from bounded_vision import SegmentQueue, WindowWorker


def prefix_count(costs, window_ms, fraction=.95):
    total = 0.; count = 0
    for cost in costs:
        if total+cost > window_ms*fraction: break
        total += cost; count += 1
    return count


class ProfiledWorker(WindowWorker):
    def open(self, queue, sample, dependency):
        gate = torch.cuda.Event(enable_timing=True); gate.record()
        with self.condition:
            self.queue, self.sample, self.dependency, self.gate = queue, sample, dependency, gate
            self.enabled = True; self.condition.notify()


class ProfiledQueue(SegmentQueue):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.submissions = []
        self.join = None

    def offer(self, sample, dependency, gate=None):
        if gate is None:
            gate = torch.cuda.Event(enable_timing=True); gate.record()
        before = self.done
        super().offer(sample, dependency, gate)
        if self.done > before: self.submissions.append(time.perf_counter())

    def prefix(self, sample, dependency, count):
        assert self.done == 0 and 0 <= count <= len(self.graphs)
        if not count: return
        gate = torch.cuda.Event(enable_timing=True); gate.record()
        self.offer(sample, dependency, gate)
        with torch.cuda.stream(self.side):
            for graph in self.graphs[1:count]:
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record(); graph.replay(); end.record()
                self.events.append((begin,end,gate)); self.last = end
                self.done += 1; self.submissions.append(time.perf_counter())

    def finish(self, sample):
        full_graphs, full_input, full_boundaries = self.continuation or (self.graphs,self.input,self.boundaries)
        with torch.cuda.stream(self.full):
            before, joined, copied = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            before.record()
            if self.last is not None:
                self.full.wait_event(self.last); joined.record()
                if self.continuation is not None:
                    src, dst = self.boundaries[self.done-1], full_boundaries[self.done-1]
                    dst.copy_(src); self.copy_bytes = src.numel()*src.element_size()
            else:
                joined.record(); self.first.record()
                full_input.copy_(sample.reshape(full_input.shape))
            copied.record()
            for graph in full_graphs[self.done:]: graph.replay()
            self.end.record()
        self.join = (before,joined,copied)
        return self.first,self.end

    def diagnostics(self, anchor, origin, window_end):
        stamp = lambda event: anchor.elapsed_time(event)
        cutoff = stamp(window_end)
        segments = [dict(index=i,start_ms=stamp(s),end_ms=stamp(e),gate_ms=stamp(g),
                         host_submitted_ms=(self.submissions[i]-origin)*1000)
                    for i,(s,e,g) in enumerate(self.events)]
        data = dict(submitted=self.done, completed_by_window_end=sum(r['end_ms']<=cutoff for r in segments),
                    window_end_ms=cutoff, segments=segments, skipped=self.skipped)
        if self.join:
            before, joined, copied = self.join
            data.update(join_wait_ms=before.elapsed_time(joined),boundary_copy_ms=joined.elapsed_time(copied))
        return data


def profile(bank, sample, repeats=12):
    rows = []
    for rep in range(repeats):
        pairs = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in bank.graphs]
        with torch.cuda.stream(bank.stream):
            bank.input.copy_(sample.reshape(bank.shape))
            for graph,(s,e) in zip(bank.graphs,pairs):
                s.record(); graph.replay(); e.record()
        bank.stream.synchronize()
        if rep >= 3: rows.append([s.elapsed_time(e) for s,e in pairs])
    return dict(rows_ms=rows,median_ms=[statistics.median(r[i] for r in rows) for i in range(len(rows[0]))],
                p90_ms=[statistics.quantiles([r[i] for r in rows],n=10,method='inclusive')[8] for i in range(len(rows[0]))])


def synthetic_prefix(full, side):
    banks=[]
    for stream in [full,side]:
        inp=torch.zeros(32,device='cuda'); stream.wait_stream(torch.cuda.current_stream())
        graphs=[];values=[];x=inp
        for factor in [2,3,4]:
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream): y=x*factor+1
            graphs.append(g);values.append(y);x=y
        stream.synchronize();banks.append((graphs,inp,values))
    fg,fi,fv=banks[0];sg,si,sv=banks[1]
    for count in range(4):
        sample=torch.full_like(fi,2)
        dep=torch.cuda.Event();dep.record()
        q=ProfiledQueue(sg,si,fv[-1],full,side,banks[0],sv)
        q.prefix(sample,dep,count);_,end=q.finish(sample);end.synchronize()
        assert torch.equal(q.output,torch.full_like(q.output,65))
    assert prefix_count([20,13,12],50)==3 and prefix_count([20,13,12],30)==1
    return dict(prefix_and_continuation_exact=True,counts_tested=[0,1,2,3],budget_check=True)
