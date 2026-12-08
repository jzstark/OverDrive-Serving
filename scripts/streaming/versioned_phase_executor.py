"""Single-writer phase leases for a bounded, cooperative research executor.

No SDK messages change. A live lease prevents the next state mutation; this
first implementation does not claim concurrent GPU ingestion and generation.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Lease:
    version: int
    source_time_ns: int


class PhaseExecutor:
    def __init__(self, backend):
        self.backend = backend
        self.version = 0
        self.live = None
        self.failed = False

    def ingest(self, data, source_time_ns):
        if self.live is not None or self.failed:
            raise RuntimeError('Previous version is leased or executor failed')
        try:
            self.backend.ingest(data)
        except BaseException:
            self.failed = True
            raise
        self.version += 1
        self.live = Lease(self.version, source_time_ns)
        return self.live

    def release(self, lease, generate=False):
        if lease is not self.live or self.failed:
            raise RuntimeError('Stale or foreign lease')
        try:
            result = self.backend.generate() if generate else self.backend.discard()
        except BaseException:
            self.failed = True
            raise
        self.live = None
        return result
