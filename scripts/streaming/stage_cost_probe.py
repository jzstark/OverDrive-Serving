"""Small pass-through stage observer; CUDA is injected by the worker."""
import time


class StageCostProbe:
    def __init__(self, event_factory):
        self.event_factory = event_factory
        self.enabled = False
        self.points = {}

    def mark(self, name):
        if self.enabled and name not in self.points:
            event = self.event_factory()
            event.record()
            self.points[name] = (event, time.monotonic_ns())

    def begin(self, enabled):
        self.enabled = enabled
        self.points = {}
        self.mark('model_begin')

    def wrap(self, obj, name, before=None, after=None):
        original = getattr(obj, name)
        def call(*args, **kwargs):
            if before:
                self.mark(before)
            result = original(*args, **kwargs)
            if after:
                self.mark(after)
            return result
        setattr(obj, name, call)

    def result(self):
        # Caller must have synchronized once at the end, never between stages.
        if not self.enabled:
            return None
        required = ('model_begin', 'vision_end', 'expert_begin', 'model_end')
        if not all(k in self.points for k in required):
            raise ValueError('missing stage boundary')
        origin = self.points['model_begin'][0]
        elapsed = {k: origin.elapsed_time(e) for k, (e, _) in self.points.items()}
        return dict(cuda_offsets_ms=elapsed,
                    host_offsets_ns={k: t-self.points['model_begin'][1] for k, (_, t) in self.points.items()},
                    ingest_ms=elapsed['expert_begin'],
                    generation_ms=elapsed['model_end']-elapsed['expert_begin'],
                    model_ms=elapsed['model_end'])
