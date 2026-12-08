"""Executor for backends that split the history update from the trajectory.

Each ingested frame takes one of two paths, ingest -> generate -> advance or
ingest -> advance. The backend's `generate` only computes the output; the
executor calls `advance` exactly once per ingested frame, so a frame with a
trajectory never moves the history twice. A live lease blocks the next ingest,
so only one version exists at a time.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Lease:
    version: int
    frame: object
    source_ms: float


class Executor:
    def __init__(self, call):
        self.call = call            # WorkerClient.call or InProcessClient.call
        self.live = None
        self.version = 0
        self.ingested = 0
        self.advanced = 0

    def ingest(self, inputs, frame, source_ms):
        if self.live is not None:
            raise RuntimeError('previous version is still leased')
        self.call('ingest', inputs=str(inputs), frame=frame)
        self.version += 1
        self.ingested += 1
        self.live = Lease(self.version, frame, source_ms)
        return self.live

    def release(self, lease, generate):
        if lease is not self.live:
            raise RuntimeError('stale or foreign lease')
        out = self.call('generate') if generate else None
        self.call('advance')
        self.advanced += 1
        self.live = None
        return out
