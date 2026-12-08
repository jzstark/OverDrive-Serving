"""avh_sdk —— OverDrive harness 的进程内测量 SDK（spec §4.4）。

基础层零三方依赖，以 ``pip install -e harness/sdk`` 装进每个 workload 环境。
"""

from . import artifacts, clock, ipc, schema
from .buffer import BoundedBuffer
from .recorder import (
    Recorder,
    close,
    counter,
    cuda_span,
    emit,
    frame_lifecycle,
    get,
    init,
    object_state,
    resolve_cuda_spans,
    span,
    stage_lifecycle,
    transfer_complete,
    transfer_start,
)
from .schema import EVENT_FIELDS, SCHEMA_VERSION
from .writer import JsonlWriter

__all__ = [
    "artifacts",
    "clock",
    "ipc",
    "schema",
    "BoundedBuffer",
    "JsonlWriter",
    "Recorder",
    "EVENT_FIELDS",
    "SCHEMA_VERSION",
    "init",
    "get",
    "span",
    "counter",
    "emit",
    "frame_lifecycle",
    "stage_lifecycle",
    "transfer_start",
    "transfer_complete",
    "object_state",
    "cuda_span",
    "resolve_cuda_spans",
    "close",
]
