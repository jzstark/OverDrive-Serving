"""CUDA event bridge（spec §4.4，可选层）。

**不 import torch**——torch 由调用方传入（`sdk.cuda_span(..., torch=torch)`），
因此本模块随 SDK 装进任何 workload 环境都不引入依赖，也不要求装 torch。

spec §4.4 的三条计时纪律，本模块逐条落地：

1. **host span 只表示 API/launch 边界**，不得当作 GPU 执行时间。异步 launch 下
   host span 可以只有几十 µs 而 kernel 跑了 30ms，两者是不同的量。
2. **不插入全局 synchronize**。CUDA event pair 在 stage 边界 record，request 完成后
   用 ``event.query()`` 异步轮询；只有 query 为真才取 ``elapsed_time``，故不阻塞被测路径。
3. 事件携带 ``clock_kind ∈ {host, cuda}`` 与 ``completion_source``，
   host 与 device 两个数**分列**，永不相加。

落盘形态（docs/schema.md 登记）：

- host 边界 → 一条 ``span``，``payload.clock_kind="host"``、``payload.gpu_pending=true``；
- device 时长 → 一条 ``counter``（``name="gpu_active_ns"``），**共用同一 ``span_id``**，
  ``payload.clock_kind="cuda"``、``completion_source="cuda_event"``。

未被解析的 span 留着 ``gpu_pending`` 而没有配对 counter，离线即算作
GPU timing coverage 缺口——**不许拿 host span 顶替**。
"""

from . import clock


class CudaSpans:
    """挂在 Recorder 上的 CUDA event 管理器。一个进程一份。"""

    def __init__(self, recorder):
        self._rec = recorder
        self._pending = []          # [(span_id, stage, kw, start_ev, end_ev, torch)]
        self._free = []             # 用完归还的 event pair，复用而不是每次新建
        self._resolved = 0
        self._unresolved_at_close = 0
        self._peak_pending = 0

    def _take_pair(self, torch):
        """从池里取一对 event。CUDA event 可以重复 record，不必每 span 新建。"""
        if self._free:
            return self._free.pop()
        return (torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True))

    def span(self, stage, torch, stream=None, **kw):
        return _CudaSpan(self, stage, torch, stream, kw)

    def _register(self, span_id, stage, kw, start_ev, end_ev, torch):
        self._pending.append((span_id, stage, kw, start_ev, end_ev, torch))
        if len(self._pending) > self._peak_pending:
            self._peak_pending = len(self._pending)

    def resolve(self, block=False):
        """把已完成的 event pair 变成 ``gpu_active_ns`` counter。

        ``block=False``（production 热路径）：只处理 ``query()`` 已为真的，不阻塞。
        ``block=True``（teardown）：同步收尾，把剩余的全部取回。测量窗口此时已关闭。

        返回**本次**解析条数（不是累计——累计见 ``coverage()``）。
        """
        still, n = [], 0
        for item in self._pending:
            span_id, stage, kw, start_ev, end_ev, torch = item
            if not block and not end_ev.query():
                still.append(item)
                continue
            if block:
                end_ev.synchronize()
            ms = start_ev.elapsed_time(end_ev)       # float ms，device 时钟
            payload = {
                "clock_kind": "cuda",
                "completion_source": "cuda_event",
                "span_id": span_id,
                "blocking_query": bool(block),
            }
            self._rec.counter(
                "gpu_active_ns", int(round(ms * 1e6)),
                stage=stage, span_id=span_id, payload=payload, **kw
            )
            self._resolved += 1
            n += 1
            self._free.append((start_ev, end_ev))
        self._pending = still
        return n

    def coverage(self):
        """GPU timing 探针的 coverage/calibration 记录（spec §5.5 最后一条）。"""
        n_pending = len(self._pending)
        total = self._resolved + n_pending + self._unresolved_at_close
        return {
            "probe": "cuda_event",
            "resolved": self._resolved,
            "unresolved": n_pending + self._unresolved_at_close,
            "coverage": "complete" if total and not (n_pending + self._unresolved_at_close)
                        else ("partial" if self._resolved else "unavailable"),
            "n_spans": total,
            "peak_pending": self._peak_pending,
            "pool_size": len(self._free),
        }

    def close(self):
        self._unresolved_at_close = len(self._pending)
        self._pending = []


class _CudaSpan:
    """host span + CUDA event pair。``__exit__`` 不 synchronize。"""

    __slots__ = ("_mgr", "_stage", "_torch", "_kw", "_start", "_end",
                 "_host_span", "_stream", "span_id")

    def __init__(self, mgr, stage, torch, stream, kw):
        self._mgr = mgr
        self._stage = stage
        self._torch = torch
        self._stream = stream
        self._kw = kw
        self._start = self._end = None
        self._host_span = None
        self.span_id = None

    def __enter__(self):
        t = self._torch
        dev = self._kw.pop("device_id", None)
        if dev is None:
            dev = t.cuda.current_device()
        # stream 在 enter 时取一次并留着：__exit__ 再问一次不但白花约 2µs，
        # 还可能把 end event 记到另一条 stream 上，那样 elapsed_time 就没意义了。
        # torch.cuda.current_stream() 内部会查 os.environ（实测是本探针的最大单项开销），
        # 因此热路径上的调用方应当把 stream 直接传进来。
        stream = self._stream = (self._stream if self._stream is not None
                                 else t.cuda.current_stream())
        self._kw["device_id"] = dev
        self._kw["cuda_stream_id"] = self._kw.get("cuda_stream_id") or stream.cuda_stream

        payload = dict(self._kw.pop("payload", None) or {})
        payload.update({"clock_kind": "host", "gpu_pending": True})
        self._host_span = self._mgr._rec.span(self._stage, payload=payload, **self._kw)
        self._host_span.__enter__()
        self.span_id = self._host_span.span_id

        self._start, self._end = self._mgr._take_pair(t)
        self._start.record(stream)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._end.record(self._stream)
        self._host_span.__exit__(exc_type, exc, tb)
        # host span 的 kw 已被它消费；counter 只需要 frame/request 关联字段
        kw = {k: v for k, v in self._kw.items()
              if k in ("frame_id", "request_id", "scene_id",
                       "device_id", "cuda_stream_id")}
        self._mgr._register(self.span_id, self._stage, kw,
                            self._start, self._end, self._torch)
        return False


def cuda_transfer_timer(torch, stream=None):
    """给异步 H2D/D2H 搬运用的 event pair（spec §5.5 的 ``completion_source=cuda_event``）。

    用法::

        tm = cuda_transfer_timer(torch); tm.start()
        dst.copy_(src, non_blocking=True)
        tm.stop()
        ...
        if tm.ready():
            sdk.transfer_complete(tid, completion_source="cuda_event",
                                  duration_ns=tm.duration_ns(), physical_bytes=n)

    只给 ``duration_ns``——device 时钟与 host ``CLOCK_MONOTONIC_RAW`` 不同域，
    硬凑 ``start_ns``/``complete_ns`` 就是估造（spec §5.5）。
    """
    return _TransferTimer(torch, stream)


class _TransferTimer:
    __slots__ = ("_t", "_stream", "_a", "_b")

    def __init__(self, torch, stream):
        self._t = torch
        # stream 只解析一次：current_stream() 内部查 os.environ，
        # 放在 start/stop 里就是每条 leg 白花两次
        self._stream = stream if stream is not None else torch.cuda.current_stream()
        self._a = torch.cuda.Event(enable_timing=True)
        self._b = torch.cuda.Event(enable_timing=True)

    def start(self):
        self._a.record(self._stream)

    def stop(self):
        self._b.record(self._stream)

    def ready(self):
        return self._b.query()

    def duration_ns(self):
        return int(round(self._a.elapsed_time(self._b) * 1e6))


def host_clock_now_ns():
    """便于 bridge 使用方与 SDK 保持同一 host 时钟域。"""
    return clock.now_ns()
