"""PyTorch backend for programs with history: separates the history update from the trajectory.

The program's entry provides `load()`, `call()` (the released full call), and the
split it exposes at its generator boundary: `update()` runs the stages that write
the history and returns a ticket, `finish(ticket)` runs the stages that compute
the trajectory, `close(ticket)` ends a frame without them. `snapshot()` and
`restore()` save and restore the history so plans replay from one state.
`prepare(bundle, request)`, if present, is the CPU part of a frame; the worker
runs it ahead of the GPU.

The backend applies the tool settings of theta to what `load()` exposes:

* precision=fp16 -- half weights on each module in `regions`, inputs cast, outputs restored;
* compile        -- torch.compile (reduce-overhead) on each module in `regions`;
* init           -- the guards in `guards` (the description's guard_source): setup runs once;
* workers=n      -- each installer in `items` maps its stage over the items on n threads.
"""
import time

from ..backend import Backend


class PyTorchStream(Backend):
    name = 'pytorch-stream'
    ops = frozenset({'ingest', 'generate', 'advance'})
    settings = {'precision': ('native', 'fp16'), 'compile': (0, 1), 'init': (0, 1), 'workers': (0, 3, 6)}

    def start(self, program, theta):
        import torch
        self.program, self.theta = program, theta
        b = self.bundle = program.load()
        half, compiled = theta.get('precision', 'native') == 'fp16', bool(theta.get('compile'))
        for module in b.get('regions', {}).values():
            if half or compiled:
                _transform(torch, module, half, compiled)
        if theta.get('init'):
            for guard in b.get('guards', {}).values():
                guard()
        self.pool = None
        if theta.get('workers'):
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(max_workers=theta['workers'])
            for install in b.get('items', {}).values():
                install(self.pool)
        self.ticket = None
        self.finished = False
        self.saved = None

    def prepare(self, request):
        if hasattr(self.program, 'prepare'):
            return self.program.prepare(self.bundle, request)
        return request

    def _ctx(self):
        return self.program.context(self.bundle)

    def run(self, request):
        start = time.perf_counter()
        with self._ctx():
            out = self.program.call(self.bundle, request)
        out.engine_ms = (time.perf_counter() - start) * 1000
        return out

    def ingest(self, request):
        assert self.ticket is None, 'previous frame not advanced'
        with self._ctx():
            self.ticket = self.program.update(self.bundle, request)
        self.finished = False

    def generate(self):
        start = time.perf_counter()
        with self._ctx():
            out = self.program.finish(self.bundle, self.ticket)
        self.finished = True
        out.engine_ms = (time.perf_counter() - start) * 1000
        return out

    def advance(self):
        # The memory update already ran in ingest; a frame without a trajectory closes its continuation.
        if not self.finished:
            self.program.close(self.bundle, self.ticket)
        self.ticket = None

    def mark(self):
        with self._ctx():
            self.saved = self.program.snapshot(self.bundle)

    def reset(self):
        if self.saved is not None:
            with self._ctx():
                self.program.restore(self.bundle, self.saved)
        self.ticket = None

    def installed(self):
        m = self.bundle['model']
        regions = {name: dict(dtypes=sorted({str(p.dtype) for p in r.parameters()}),
                              compiled=bool(getattr(r, '_od_compiled', False)))
                   for name, r in self.bundle.get('regions', {}).items()}
        return dict(model=type(m).__name__, parameters=sum(p.numel() for p in m.parameters()),
                    dtypes=sorted({str(p.dtype) for p in m.parameters()}), regions=regions,
                    guards=sorted(self.bundle.get('guards', {})) if self.theta.get('init') else [],
                    item_workers=self.theta.get('workers', 0))

    def stop(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)

    def build(self):
        import torch
        return dict(torch=torch.__version__)


def _transform(torch, module, half, compiled):
    """Half weights and/or compilation of one module, keeping its float interface."""
    if half:
        module.half()
    forward = module.forward
    if compiled:
        forward = torch.compile(forward, mode='reduce-overhead')
        module._od_compiled = True

    def wrapped(x, delegate=forward):
        with torch.autocast('cuda', dtype=torch.float16):
            value = delegate(x.half() if half else x)
        return type(value)(v.float() for v in value) if isinstance(value, (list, tuple)) else value.float()
    module.forward = wrapped
