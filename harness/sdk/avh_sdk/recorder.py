"""harness SDK 主体（spec §4.4）。

注入每个被测进程。基础层零三方依赖（纯 stdlib），CUDA event / NVML / tensor tap 等
在 M0b 以可选 bridge 追加，不反向污染本层。
"""

import contextvars
import itertools
import os
import socket
import threading
from typing import Optional

from . import artifacts, clock
from .buffer import BoundedBuffer
from .schema import (
    COMPLETION_SOURCES,
    EVENT_FIELDS,
    FRAME_STATES,
    IO_SOURCES,
    OBJECT_KINDS,
    OBJECT_STATES,
    SCHEMA_VERSION,
    STAGE_STATES,
    TIERS,
    TRANSFER_REASONS,
    _validate_in,
    validate_event_type,
    validate_stage,
)
from .writer import JsonlWriter

#: 当前活跃 span 的 span_id。contextvars 在新线程中从空上下文开始，
#: 因此 span 树天然按线程嵌套，不会跨线程串成假父子关系。
_current_span: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "avh_current_span", default=None
)


class Recorder:
    def __init__(
        self,
        run_id,
        workload,
        proc_role,
        out_dir=None,
        *,
        capacity=100_000,
        drop_policy="drop_newest",
        flush_interval_s=0.1,
        host_id=None,
        artifact_root=None,
    ):
        self.run_id = run_id
        self.workload = workload
        self.proc_role = proc_role
        self.host_id = host_id or socket.gethostname()
        self.pid = os.getpid()
        self.proc_id = "%s.%d" % (proc_role, self.pid)
        self.buffer = BoundedBuffer(capacity, drop_policy)
        self.artifact_root = artifact_root or out_dir

        self._span_ids = itertools.count()
        self._stage_ids = itertools.count()
        self._transfer_ids = itertools.count()
        self._reported_dropped = 0
        self._closed = False
        self._cuda = None

        self.writer = None
        if out_dir is not None:
            path = os.path.join(out_dir, "events.%s.jsonl" % self.proc_id)
            self.writer = JsonlWriter(
                path, self.buffer, flush_interval_s, on_flush=self._report_dropped
            ).start()

    # ---- 事件构造 ------------------------------------------------------

    def emit(
        self,
        event_type,
        *,
        frame_id=None,
        request_id=None,
        scene_id=None,
        stage=None,
        span_id=None,
        parent_span_id=None,
        t_start_ns=None,
        t_end_ns=None,
        device_id=None,
        cuda_stream_id=None,
        source_stream_id=None,
        payload=None,
    ):
        """写一条事件。返回 False 表示 buffer 已满、该事件被丢弃。"""
        validate_event_type(event_type)
        validate_stage(stage)
        event = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "workload": self.workload,
            "host_id": self.host_id,
            "proc_role": self.proc_role,
            "proc_id": self.proc_id,
            "pid": self.pid,
            "tid": threading.get_native_id(),
            "event_seq": None,  # 由 buffer.append 在锁内分配（见 buffer.py）
            "clock_domain": clock.CLOCK_DOMAIN,
            "device_id": device_id,
            "cuda_stream_id": cuda_stream_id,
            "source_stream_id": source_stream_id,
            "frame_id": frame_id,
            "request_id": request_id,
            "scene_id": scene_id,
            "stage": stage,
            "event_type": event_type,
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "t_start_ns": t_start_ns if t_start_ns is not None else clock.now_ns(),
            "t_end_ns": t_end_ns,
            "payload": payload or {},
        }
        return self.buffer.append(event)

    # ---- span / counter ------------------------------------------------

    def span(self, stage, **kw):
        """L0 打点上下文管理器，可嵌套；``parent_span_id`` 自动填充。"""
        return _Span(self, validate_stage(stage), kw)

    def counter(self, name, value, **kw):
        payload = dict(kw.pop("payload", None) or {})
        payload.update({"name": name, "value": value})
        return self.emit("counter", payload=payload, **kw)

    # ---- artifact（spec §5.4） -----------------------------------------

    def write_artifact(self, kind, data, metadata=None, *, fmt=None,
                       compression=None, event_type="artifact_ref", **kw):
        """大对象落盘 + 发 ``artifact_ref``（或 ``frame_output_ref``）事件，返回 ref。"""
        if self.artifact_root is None:
            raise RuntimeError("Recorder 未配 out_dir/artifact_root，无法写 artifact")
        ref = artifacts.write_artifact(
            self.artifact_root, kind, data, metadata, fmt=fmt, compression=compression
        )
        self.emit(event_type, payload=dict(ref), **kw)
        return ref

    # ---- lifecycle（spec §3.3 / §4.2） ---------------------------------

    def frame_lifecycle(
        self,
        state,
        frame_id,
        *,
        t_ns=None,
        deadline_ns=None,
        reason=None,
        queue_name=None,
        payload=None,
        **kw
    ):
        """一次状态转移一条事件（append-only）。

        ``t_start_ns`` 即该状态的发生时刻，离线按 ``state`` 透视即还原 spec §3.3 的
        ``t_scheduled_ns/t_offered_ns/...``。**不在事件里重复携带此前各状态的时间戳**：
        重复即有二次真相，而 ``t_offered`` 是 deadline 起点，只能有一处来源。

        状态机合法性不在此校验——``scheduled/offered`` 由 driver 进程发、
        ``started/first_output/...`` 由 adapter 进程发，没有任何单个进程看得见完整状态机。
        转移合法性属汇聚后的 sanity 检查。
        """
        if state not in FRAME_STATES:
            raise ValueError("未知 frame lifecycle 状态 %r" % (state,))
        body = dict(payload or {})
        body["state"] = state
        if deadline_ns is not None:
            body["deadline_ns"] = deadline_ns
        if reason is not None:
            body["reason"] = reason
        if queue_name is not None:
            body["queue_name"] = queue_name
        return self.emit(
            "frame_lifecycle", frame_id=frame_id, t_start_ns=t_ns, payload=body, **kw
        )

    def new_stage_instance_id(self):
        return "%s:st%d" % (self.proc_id, next(self._stage_ids))

    def stage_lifecycle(
        self,
        state,
        stage,
        stage_instance_id,
        frame_id=None,
        *,
        resource_class=None,
        dependency_ids=None,
        reason=None,
        t_ns=None,
        payload=None,
        **kw
    ):
        """``state=ready`` 表示依赖已满足、资源可用即可执行——``exploitable_bubble_ratio``
        的分子依赖它（spec §6）。``blocked`` 必须给 reason。无法从原 workload 暴露 ready
        时应标记 coverage partial，**不得事后从 GPU idle 猜造**。"""
        if state not in STAGE_STATES:
            raise ValueError("未知 stage lifecycle 状态 %r" % (state,))
        if state == "blocked" and not reason:
            raise ValueError("blocked 状态必须给出 reason（spec §4.2）")
        body = dict(payload or {})
        body["state"] = state
        body["stage_instance_id"] = stage_instance_id
        if resource_class is not None:
            body["resource_class"] = resource_class
        if dependency_ids is not None:
            body["dependency_ids"] = list(dependency_ids)
        if reason is not None:
            body["reason"] = reason
        return self.emit(
            "stage_lifecycle",
            stage=stage,
            frame_id=frame_id,
            t_start_ns=t_ns,
            payload=body,
            **kw
        )

    # ---- CUDA event bridge（spec §4.4，可选层） --------------------------

    @property
    def cuda(self):
        """惰性建管理器：不碰 torch，没装 torch 的进程也不受影响。"""
        if self._cuda is None:
            from .cuda import CudaSpans
            self._cuda = CudaSpans(self)
        return self._cuda

    def cuda_span(self, stage, torch, stream=None, **kw):
        """GPU stage 的 host 边界 + device 时长。见 ``avh_sdk.cuda`` 的计时纪律。

        热路径上把 ``stream`` 传进来：不传则每次调 ``torch.cuda.current_stream()``，
        它内部要查 ``os.environ``，实测是本探针最大的单项开销。
        """
        return self.cuda.span(validate_stage(stage), torch, stream, **kw)

    def resolve_cuda_spans(self, block=False):
        """轮询已完成的 CUDA event pair。热路径用 ``block=False``。"""
        return self.cuda.resolve(block=block) if self._cuda is not None else 0

    # ---- memory-hierarchy data movement（spec §5.5） --------------------

    def new_transfer_id(self):
        return "%s:tr%d" % (self.proc_id, next(self._transfer_ids))

    def transfer_start(
        self,
        object_id,
        object_kind,
        src_tier,
        dst_tier,
        logical_bytes,
        *,
        flow_id=None,
        reason="other",
        is_async=True,
        enqueue_ns=None,
        dtype=None,
        token_count=None,
        block_count=None,
        layer_begin=None,
        layer_end=None,
        stage="data_move",
        payload=None,
        **kw
    ):
        """搬运入队。**只记 enqueue**，实际完成由 ``transfer_complete`` 补齐。

        返回 ``transfer_id``。单腿搬运的 ``flow_id`` 默认等于 ``transfer_id``；
        GPU→CPU→NVMe 这类多腿搬运由调用方显式串同一个 ``flow_id``（spec §5.5）。

        静态字段（object/tier/bytes/…）只写在 start 这一条上，complete 不重复携带——
        重复即有二次真相。离线按 ``transfer_id`` 合并两条即得完整记录。
        """
        _validate_in(object_kind, OBJECT_KINDS, "object_kind")
        _validate_in(src_tier, TIERS, "src_tier")
        _validate_in(dst_tier, TIERS, "dst_tier")
        _validate_in(reason, TRANSFER_REASONS, "reason")
        tid = self.new_transfer_id()
        body = dict(payload or {})
        body.update({
            "transfer_id": tid,
            "flow_id": flow_id or tid,
            "phase": "start",
            "object_id": object_id,
            "object_kind": object_kind,
            "src_tier": src_tier,
            "dst_tier": dst_tier,
            "logical_bytes": logical_bytes,
            "reason": reason,
            "async": bool(is_async),
            "enqueue_ns": enqueue_ns if enqueue_ns is not None else clock.now_ns(),
            "dtype": dtype,
            "token_count": token_count,
            "block_count": block_count,
            "layer_begin": layer_begin,
            "layer_end": layer_end,
        })
        self.emit("transfer", stage=stage, t_start_ns=body["enqueue_ns"],
                  payload=body, **kw)
        return tid

    def transfer_complete(
        self,
        transfer_id,
        *,
        completion_source,
        physical_bytes=None,
        start_ns=None,
        complete_ns=None,
        duration_ns=None,
        io_source=None,
        stage="data_move",
        payload=None,
        **kw
    ):
        """搬运完成。

        计时口径二选一，**没有第三种**（spec §5.5「置 null 而非估造」）：

        - 同一时钟域拿得到 ``start_ns``/``complete_ns`` → 队列等待与实际搬运可分离；
        - 只有设备事件给的 ``duration_ns`` → start/complete 置 null，靠
          ``completion_source`` 说明来源。

        两者都没有就报错——把 ``transfer_complete`` 的调用时刻当完成时刻，
        等于把 copy-engine 队列等待并进带宽，正是本条要防的事。
        """
        _validate_in(completion_source, COMPLETION_SOURCES, "completion_source")
        if io_source is not None:
            _validate_in(io_source, IO_SOURCES, "io_source")
        has_pair = start_ns is not None and complete_ns is not None
        if not has_pair and duration_ns is None:
            raise ValueError(
                "transfer_complete 需要 (start_ns, complete_ns) 或 duration_ns 之一；"
                "缺失时置 null 而非用调用时刻估造（spec §5.5）"
            )
        body = dict(payload or {})
        body.update({
            "transfer_id": transfer_id,
            "phase": "complete",
            "physical_bytes": physical_bytes,
            "start_ns": start_ns,
            "complete_ns": complete_ns,
            "duration_ns": duration_ns,
            "completion_source": completion_source,
            "io_source": io_source,
        })
        return self.emit("transfer", stage=stage, payload=body, **kw)

    def object_state(
        self,
        object_id,
        object_kind,
        tier,
        state,
        *,
        logical_bytes=None,
        physical_bytes=None,
        t_ns=None,
        payload=None,
        **kw
    ):
        """对象在某 tier 上的生命周期转移（spec §5.5）。

        allocate→resident→evict→free 的序列使各 tier 占用量、KV block 驻留时间和
        未释放对象可离线重建；序列不完整计入 sanity failure。
        """
        _validate_in(object_kind, OBJECT_KINDS, "object_kind")
        _validate_in(tier, TIERS, "tier")
        _validate_in(state, OBJECT_STATES, "state")
        body = dict(payload or {})
        body.update({
            "object_id": object_id,
            "object_kind": object_kind,
            "tier": tier,
            "state": state,
            "logical_bytes": logical_bytes,
            "physical_bytes": physical_bytes,
        })
        return self.emit("object_state", t_start_ns=t_ns, payload=body, **kw)

    def scene_reset(self, scene_id, *, t_ns=None, payload=None, **kw):
        """场景边界：重置相似度、跨帧 KV 与历史状态（spec §3.3）。"""
        return self.emit(
            "scene_reset", scene_id=scene_id, t_start_ns=t_ns, payload=payload, **kw
        )

    def replay_not_ready(self, frame_id, *, t_ns=None, payload=None, **kw):
        """预取未完成仍按外生节拍释放（spec §3.1）。测量窗口内任何一条都使该 run 的
        headline latency/goodput 失效，只保留为 replay-storage 诊断。"""
        return self.emit(
            "replay_not_ready",
            frame_id=frame_id,
            t_start_ns=t_ns,
            payload=payload,
            **kw
        )

    # ---- 丢失检测 ------------------------------------------------------

    def _report_dropped(self):
        """由 writer 在每轮 drain 之后调用：此刻 buffer 刚腾空，汇总事件不会自己被丢掉。"""
        total = self.buffer.dropped
        if total == self._reported_dropped:
            return
        delta = total - self._reported_dropped
        self._reported_dropped = total
        self.emit(
            "events_dropped",
            payload={
                "dropped_total": total,
                "dropped_delta": delta,
                "capacity": self.buffer.capacity,
                "policy": self.buffer.policy,
            },
        )

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._cuda is not None:
            # 测量窗口已关闭，此处允许同步收尾。CUDA context 若已死则如实记为
            # 未解析（进 coverage），不静默吞掉。
            try:
                self._cuda.resolve(block=True)
            except Exception as e:      # noqa: BLE001
                self.emit("counter", payload={
                    "name": "cuda_span_resolve_failed", "value": 1,
                    "error": type(e).__name__})
            self.emit("counter", payload={
                "name": "cuda_event_coverage", "value": 1, **self._cuda.coverage()})
            self._cuda.close()
        if self.writer is not None:
            self.writer.close()


class _Span:
    __slots__ = ("_rec", "_stage", "_kw", "_span_id", "_token", "_t0")

    def __init__(self, rec, stage, kw):
        self._rec = rec
        self._stage = stage
        self._kw = kw
        self._span_id = None
        self._token = None
        self._t0 = None

    def __enter__(self):
        self._span_id = "%s:%d" % (self._rec.proc_id, next(self._rec._span_ids))
        self._token = _current_span.set(self._span_id)
        self._t0 = clock.now_ns()
        return self

    @property
    def span_id(self):
        return self._span_id

    def __exit__(self, exc_type, exc, tb):
        t1 = clock.now_ns()
        parent = self._token.old_value
        _current_span.reset(self._token)
        if parent is contextvars.Token.MISSING:
            parent = None
        payload = dict(self._kw.pop("payload", None) or {})
        if exc_type is not None:
            payload["exception"] = exc_type.__name__
        self._rec.emit(
            "span",
            stage=self._stage,
            span_id=self._span_id,
            parent_span_id=parent,
            t_start_ns=self._t0,
            t_end_ns=t1,
            payload=payload,
            **self._kw,
        )
        return False


# ---- 模块级单例（spec §4.4 的 sdk.init / sdk.span / ... 形态） ------------

_recorder = None


def init(run_id, workload, proc_role, out_dir=None, **kw):
    global _recorder
    if _recorder is not None:
        raise RuntimeError("sdk.init 已调用过；一个进程只允许一个 Recorder")
    _recorder = Recorder(run_id, workload, proc_role, out_dir, **kw)
    return _recorder


def get():
    if _recorder is None:
        raise RuntimeError("sdk.init 尚未调用")
    return _recorder


def span(stage, **kw):
    return get().span(stage, **kw)


def counter(name, value, **kw):
    return get().counter(name, value, **kw)


def emit(event_type, **kw):
    return get().emit(event_type, **kw)


def frame_lifecycle(state, frame_id, **kw):
    return get().frame_lifecycle(state, frame_id, **kw)


def stage_lifecycle(state, stage, stage_instance_id, frame_id=None, **kw):
    return get().stage_lifecycle(state, stage, stage_instance_id, frame_id, **kw)


def transfer_start(object_id, object_kind, src_tier, dst_tier, logical_bytes, **kw):
    return get().transfer_start(
        object_id, object_kind, src_tier, dst_tier, logical_bytes, **kw
    )


def transfer_complete(transfer_id, **kw):
    return get().transfer_complete(transfer_id, **kw)


def object_state(object_id, object_kind, tier, state, **kw):
    return get().object_state(object_id, object_kind, tier, state, **kw)


def cuda_span(stage, torch, stream=None, **kw):
    return get().cuda_span(stage, torch, stream, **kw)


def resolve_cuda_spans(block=False):
    return get().resolve_cuda_spans(block=block)


def close():
    global _recorder
    if _recorder is not None:
        _recorder.close()
        _recorder = None


__all__ = [
    "Recorder",
    "EVENT_FIELDS",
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
