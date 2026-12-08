"""One outstanding vision segment; shared SM subset early, full stream for drain."""
import ctypes
import threading
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _sm_ids(out):
    sm = tl.inline_asm_elementwise('mov.u32 $0, %smid;', constraints='=r', args=[], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(out + tl.program_id(0), sm)


def streams(cap):
    full = torch.cuda.Stream()
    side = torch.cuda.Stream()
    owner = None
    counts = [128, 128]
    if cap:
        owner = ctypes.CDLL('/work/artifacts/green_context_bridge.so')
        owner.overlap_create.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64)]
        h = (ctypes.c_uint64*4)()
        assert owner.overlap_create(128-cap, h) == 0
        counts = list(h)[2:]
        assert counts[1] == cap
        side = torch.cuda.ExternalStream(h[1])
    # Graph resource domain follows capture, not the stream used for replay.
    ids = torch.empty(4096, device='cuda', dtype=torch.int32)
    observed = {}
    for origin, capture_stream in [('full', full), ('restricted', side)]:
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream): _sm_ids[(4096,)](ids)
        capture_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream): _sm_ids[(4096,)](ids)
        for target, replay_stream in [('side', side), ('full', full)]:
            with torch.cuda.stream(replay_stream): graph.replay()
            replay_stream.synchronize()
            observed[origin+'_'+target] = sorted(set(ids.cpu().tolist()))
    if cap:
        assert len(observed['restricted_side']) <= cap, observed
        assert len(observed['full_full']) > cap, observed
    return full, side, owner, dict(requested=cap, actual_counts=counts, graph_sm_ids=observed)


class SegmentQueue:
    def __init__(self, graphs, inp, output, full, side, continuation=None, boundaries=None):
        self.graphs, self.input, self.output = graphs, inp, output
        self.full, self.side = full, side
        self.continuation = continuation
        self.boundaries = boundaries
        self.copy_bytes = 0
        self.done = 0
        self.last = None
        self.first = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.skipped = 0
        self.events = []

    def offer(self, sample, dependency, gate=None):
        if self.done == len(self.graphs): return
        if self.last is not None and not self.last.query():
            self.skipped += 1
            return
        # Gate against A's already-submitted work, not host method entry alone.
        if gate is None:
            gate = torch.cuda.Event()
            gate.record()
        with torch.cuda.stream(self.side):
            self.side.wait_event(dependency)
            self.side.wait_event(gate)
            if not self.done:
                self.first.record()
                self.input.copy_(sample.reshape(self.input.shape))
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            self.graphs[self.done].replay()
            end.record()
        self.events.append((begin, end, gate))
        self.last = end
        self.done += 1

    def finish(self, sample):
        full_graphs, full_input, full_boundaries = self.continuation or (self.graphs, self.input, self.boundaries)
        with torch.cuda.stream(self.full):
            if self.last is not None:
                self.full.wait_event(self.last)
                if self.continuation is not None:
                    src, dst = self.boundaries[self.done-1], full_boundaries[self.done-1]
                    dst.copy_(src)
                    self.copy_bytes = src.numel()*src.element_size()
            else:
                self.first.record()
                full_input.copy_(sample.reshape(full_input.shape))
            for graph in full_graphs[self.done:]: graph.replay()
            self.end.record()
        return self.first, self.end


class WindowWorker:
    """Persistent host submitter; no more than one unfinished GPU segment."""
    def __init__(self):
        self.condition = threading.Condition()
        self.enabled = self.stopping = False
        self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start(); self.ready.wait()
        if self.error: raise self.error

    def _run(self):
        try:
            with torch.no_grad():
                torch.cuda.set_device(0)
                self.ready.set()
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.enabled or self.stopping)
                        if self.stopping: return
                        self.queue.offer(self.sample, self.dependency, self.gate)
                        if self.queue.done == len(self.queue.graphs): self.enabled = False
                    time.sleep(.00005)
        except BaseException as error:
            self.error = error; self.ready.set()

    def open(self, queue, sample, dependency):
        gate = torch.cuda.Event(); gate.record()
        with self.condition:
            self.queue, self.sample, self.dependency, self.gate = queue, sample, dependency, gate
            self.enabled = True; self.condition.notify()

    def close(self, drain=False):
        with self.condition:
            self.enabled = False
            last = self.queue.last if hasattr(self, 'queue') else None
        if self.error: raise self.error
        if drain and last is not None: torch.cuda.current_stream().wait_event(last)

    def stop(self):
        with self.condition:
            self.enabled = False; self.stopping = True; self.condition.notify()
        self.thread.join()
        if self.error: raise self.error


def synthetic(full, side):
    """Two capture banks, known partial results, transfer at every boundary."""
    banks = []
    for stream in [full, side]:
        x = torch.zeros(1024, device='cuda')
        stream.wait_stream(torch.cuda.current_stream())
        graphs, values = [], []
        for fn in [lambda x: x+1, lambda x: x*3, lambda x: x+2]:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream): y = fn(x if not values else values[-1])
            graphs.append(graph); values.append(y)
        stream.synchronize()
        banks.append((graphs, x, values))
    fg, fi, fv = banks[0]; sg, si, sv = banks[1]
    sample = torch.full_like(fi, 4)
    torch.cuda.synchronize()
    for count in range(4):
        dep = torch.cuda.Event(); dep.record()
        q = SegmentQueue(sg, si, fv[-1], full, side, banks[0], sv)
        for _ in range(count):
            q.offer(sample, dep); q.last.synchronize()
        _, end = q.finish(sample); end.synchronize()
        assert torch.equal(q.output, torch.full_like(q.output, 17))
    held = q.output.clone(); sample = sample+1
    dep = torch.cuda.Event(); dep.record()
    q = SegmentQueue(sg, si, fv[-1], full, side, banks[0], sv)
    q.offer(sample, dep)
    _, end = q.finish(sample); end.synchronize()
    assert torch.equal(q.output, torch.full_like(q.output, 20))
    assert torch.equal(held, torch.full_like(held, 17))
    return dict(partial_then_full_exact=True, consumed_buffer_exact=True, boundaries_tested=4)
