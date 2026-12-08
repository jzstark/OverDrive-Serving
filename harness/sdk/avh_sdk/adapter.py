"""Workload adapter 基类与通用 serve loop（spec §4.1 / §4.3）。

``process_frame`` 是 P1 同步 adapter 的便利接口；本 shim 把它映射到
``submit(request_id, frame_id)`` / ``output(request_id, FrameOutput)`` 的异步协议，
使 driver 侧可以有多个 outstanding request，不依赖全局串行假设。

shim 只发 ``started`` 与 ``completed`` 两个 frame lifecycle 状态：
``first_output``/``output_ready`` 的语义只有 adapter 自己知道（流式输出的首个可解析
token 在哪），必须由 adapter 内部调用 ``sdk.frame_lifecycle`` 自行发出。
"""

import queue
import socket
import threading
import traceback

from . import clock, ipc
from . import recorder as _recorder


class WorkloadAdapter:
    """每个 workload 在 ``adapters/<workload>/`` 下实现一个子类。"""

    def setup(self, cfg):
        """加载模型/检索库等。耗时计入 setup span，不混入 steady-state。"""

    def prepare(self, frame_id, paths):
        """有界 replay prefetch：在 scheduled release 之前读入原始文件 bytes。

        默认 no-op。真实 adapter 在此读盘并记 ``replay_io``；解码留到 ``sensor_ingest``。
        """

    def process_frame(self, frame):
        """每帧推理。返回 FrameOutput dict：``{trajectory|action|text: ..., aux: {}}``。"""
        raise NotImplementedError

    def teardown(self):
        pass


def serve(
    adapter,
    control_path,
    data_path,
    *,
    run_id,
    workload,
    proc_role="adapter",
    out_dir=None,
    workers=1,
):
    """连上 core 并服务到收到 teardown。阻塞直到结束。"""
    # 装模块级单例：adapter 内部按 spec §4.4 的 sdk.span(...) 形式打点
    rec = _recorder.init(run_id, workload, proc_role, out_dir)
    control = ipc.Endpoint.connect(control_path)
    data = ipc.Endpoint.connect(data_path)
    control.send({"type": "hello", "proc_id": rec.proc_id, "proc_role": proc_role})

    work = queue.Queue()
    stop = threading.Event()

    def worker():
        while True:
            item = work.get()
            if item is None:
                return
            request_id, frame_id, frame = item
            rec.frame_lifecycle("started", frame_id, request_id=request_id)
            try:
                # ``process_frame`` 保持 P1 的简洁单参接口，同时让 adapter 内部发出的
                # first_output/output_ready 与 driver 的全局 request_id 严格闭合。
                frame = dict(frame)
                frame["_avh_request_id"] = request_id
                out = adapter.process_frame(frame)
            except Exception as exc:  # adapter 崩一帧不该拖垮整个 run
                # The control-plane error message is transient.  Preserve a
                # bounded diagnostic in the event log so a completed run with
                # adapter_error is actionable rather than silently empty.
                rec.counter(
                    "adapter_error", 1, frame_id=frame_id, request_id=request_id,
                    payload={"error_type": type(exc).__name__, "message": str(exc)[:1024],
                             "traceback_tail": traceback.format_exc(limit=8)[-4096:]},
                )
                rec.frame_lifecycle(
                    "cancelled", frame_id, request_id=request_id, reason="adapter_error"
                )
                data.send(
                    {
                        "type": "error",
                        "request_id": request_id,
                        "frame_id": frame_id,
                        "message": "%s: %s" % (type(exc).__name__, exc),
                    }
                )
                continue
            # t_completed = 解析/坐标变换完毕、FrameOutput 可返回 core 的时刻，
            # 早于消息实际送达 core（后者由 core 侧另记 output_received）。
            rec.frame_lifecycle("completed", frame_id, request_id=request_id)
            data.send(
                {
                    "type": "output",
                    "request_id": request_id,
                    "frame_id": frame_id,
                    "output": out,
                    "t_completed_ns": clock.now_ns(),
                }
            )

    pool = [threading.Thread(target=worker, name="avh-worker-%d" % i) for i in range(workers)]
    for t in pool:
        t.start()

    def data_loop():
        while not stop.is_set():
            try:
                msg = data.recv(timeout=0.2)
            except socket.timeout:
                continue
            if msg is None:
                return
            if msg["type"] == "prepare":
                adapter.prepare(msg["frame_id"], msg.get("paths", []))
            elif msg["type"] == "submit":
                work.put((msg["request_id"], msg["frame_id"], msg["frame"]))

    data_thread = threading.Thread(target=data_loop, name="avh-data")
    data_thread.start()

    try:
        while True:
            msg = control.recv()
            if msg is None:
                break
            if ipc.handshake_serve(msg, control):
                continue
            if msg["type"] == "setup":
                # D4：setup 是 run 级 phase，不是帧内可调度 stage。
                with rec.span(None, payload={"phase": "setup"}):
                    adapter.setup(msg.get("cfg", {}))
                control.send({"type": "setup_done"})
            elif msg["type"] == "teardown":
                adapter.teardown()
                control.send({"type": "teardown_done"})
                break
    finally:
        stop.set()
        data_thread.join()
        for _ in pool:
            work.put(None)
        for t in pool:
            t.join()
        _recorder.close()
        data.close()
        control.close()
