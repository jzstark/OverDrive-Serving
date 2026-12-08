"""Driver 平面：帧流发生器与到达模型（spec §3.2 / §3.3）。

driver 发 ``scheduled / offered / admitted`` 与两个终止态 ``dropped / cancelled``；
``started / first_output / output_ready / completed`` 由 adapter 侧发出——没有任何单个
进程看得见完整状态机，拼接是汇聚后的事。

铁律：``t_offered`` 是外生请求被释放到 harness 队列的时刻，也是开环 deadline 的起点。
它**不因 admission、背压等待或 adapter 开始处理而后移**。因此 block 背压下等待时间表现为
queue 里的滞留，而不是把 t_offered 往后挪。
"""

import socket
import threading

from avh_sdk import clock

from .stream import sensor_paths


def scheduled_offsets(arrival, n_frames):
    """按到达模型算出各帧相对 t0 的计划释放时刻。

    返回 ``(offsets_ns, last_step_ns)``；saturate 无计划表，返回 ``(None, None)``。
    ``last_step_ns`` 是最后一帧所属速率档的标称间隔，用于定窗口右端。
    """
    policy = arrival["policy"]
    if policy == "saturate":
        return None, None
    if policy == "fixed_rate":
        step = 1e9 / arrival["playback_hz"]
        return [int(i * step) for i in range(n_frames)], int(step)
    if policy == "schedule":
        # segments: [{playback_hz, n_frames}, ...] —— 分段速率/阶跃/突发
        offsets, t, step = [], 0.0, None
        for seg in arrival["segments"]:
            step = 1e9 / seg["playback_hz"]
            for _ in range(seg["n_frames"]):
                offsets.append(int(t))
                t += step
        if len(offsets) != n_frames:
            raise ValueError(
                "schedule 各段帧数合计 %d，与流长 %d 不符" % (len(offsets), n_frames)
            )
        return offsets, int(step)
    raise ValueError("未知到达模型 %r" % (policy,))


class Driver:
    """单个 adapter 进程的帧驱动器。

    ``max_outstanding`` 同时也是 harness admission queue 的容量上限——spec §3.2 的
    ``drop_oldest`` 要求丢"尚未开始处理的最老 queued request"，若队列无界则永远不会触发
    背压。这不是新的 manifest 字段，只是队列容量的取法（见 docs/schema.md）。
    """

    def __init__(self, stream, arrival, control, data, recorder, *, deadline_ns,
                 warmup_frames=0, drain_timeout_s=30.0, prefetch_capacity=4):
        if arrival.get("cancel_inflight"):
            raise NotImplementedError(
                "cancel_inflight 在 P1 固定为 false（spec §3.2）；启用需先补 in-flight "
                "取消协议与对应的 cancelled 归因"
            )
        self.stream = stream
        self.arrival = arrival
        self.control = control
        self.data = data
        self.rec = recorder
        self.deadline_ns = deadline_ns
        self.warmup_frames = warmup_frames
        self.drain_timeout_s = drain_timeout_s
        self.prefetch_capacity = prefetch_capacity

        self.max_outstanding = arrival["max_outstanding"]
        self.backpressure = arrival.get("backpressure", "drop_oldest")
        if self.backpressure not in ("drop_oldest", "block"):
            raise ValueError("未知背压策略 %r" % (self.backpressure,))

        self._lock = threading.Condition()
        self._queue = []          # 已 offered、尚未 submit 的 (frame, request_id)
        self._inflight = {}       # request_id -> frame_id
        self._terminal = set()    # 已收到 output/error 的 request_id
        self._stop = threading.Event()
        self._receiver_failure = None
        self.counts = {"scheduled": 0, "offered": 0, "admitted": 0,
                       "dropped": 0, "cancelled": 0, "outputs": 0, "errors": 0}

    # ---- 结果接收 ------------------------------------------------------

    def _receiver(self):
        while not self._stop.is_set():
            try:
                msg = self.data.recv(timeout=0.2)
            except socket.timeout:   # D71: py3.8 的 socket.timeout 非 TimeoutError 子类；ipc.recv 超时抛前者
                continue
            except OSError as exc:
                self._set_receiver_failure("adapter data IPC error: %s" % exc)
                return
            if msg is None:
                self._set_receiver_failure("adapter data IPC closed before all requests terminated")
                return
            rid = msg.get("request_id")
            with self._lock:
                if msg["type"] == "output":
                    self.counts["outputs"] += 1
                elif msg["type"] == "error":
                    self.counts["errors"] += 1
                else:
                    continue
                # core 实际收到消息的时刻另记，不替代 adapter 侧的 t_completed（§3.3）
                self.rec.counter(
                    "output_received", 1, frame_id=msg.get("frame_id"), request_id=rid
                )
                self._inflight.pop(rid, None)
                self._terminal.add(rid)
                self._lock.notify_all()

    def _set_receiver_failure(self, message):
        with self._lock:
            if self._receiver_failure is None:
                self._receiver_failure = message
            self._lock.notify_all()

    def _raise_if_receiver_failed_locked(self):
        if self._receiver_failure is not None:
            raise RuntimeError(self._receiver_failure)

    # ---- 准入 ----------------------------------------------------------

    def _pump_locked(self):
        while self._queue and len(self._inflight) < self.max_outstanding:
            frame, rid = self._queue.pop(0)
            self._inflight[rid] = frame["frame_id"]
            self.rec.frame_lifecycle("admitted", frame["frame_id"], request_id=rid)
            self.counts["admitted"] += 1
            self.data.send({"type": "submit", "request_id": rid,
                            "frame_id": frame["frame_id"], "frame": frame})

    def _enqueue_locked(self, frame, rid):
        if len(self._queue) >= self.max_outstanding:
            if self.backpressure == "drop_oldest":
                old, old_rid = self._queue.pop(0)
                self.rec.frame_lifecycle(
                    "dropped", old["frame_id"], request_id=old_rid,
                    reason="backpressure_drop_oldest", queue_name="harness_admit",
                )
                self.counts["dropped"] += 1
            else:  # block：等队列腾位，但 t_offered 已经记过，不回填
                while len(self._queue) >= self.max_outstanding and not self._stop.is_set():
                    self._lock.wait(timeout=0.05)
                    self._pump_locked()
        self._queue.append((frame, rid))
        self._pump_locked()

    # ---- 主循环 --------------------------------------------------------

    def run(self):
        frames = self.stream["frames"]
        offsets, last_step_ns = scheduled_offsets(self.arrival, len(frames))
        recv = threading.Thread(target=self._receiver, name="avh-driver-recv")
        recv.start()

        t0 = clock.now_ns()
        prepared_to = 0
        cur_scene = None
        t_measure_start = None
        last_offered = None

        try:
            for i, frame in enumerate(frames):
                # 有界预取：始终让 adapter 领先 prefetch_capacity 帧准备 payload
                while prepared_to < min(len(frames), i + self.prefetch_capacity):
                    f = frames[prepared_to]
                    self.data.send({"type": "prepare", "frame_id": f["frame_id"],
                                    "paths": sensor_paths(f)})
                    prepared_to += 1

                if offsets is None:  # saturate：闭环维持 max_outstanding 个在途请求
                    with self._lock:
                        while (len(self._inflight) + len(self._queue) >= self.max_outstanding
                               and not self._stop.is_set()):
                            self._raise_if_receiver_failed_locked()
                            self._lock.wait(timeout=0.05)
                        self._raise_if_receiver_failed_locked()
                    t_sched = clock.now_ns()
                else:
                    t_sched = t0 + offsets[i]
                    self._sleep_until(t_sched)

                if frame["scene_id"] != cur_scene:
                    cur_scene = frame["scene_id"]
                    self.rec.scene_reset(cur_scene)

                rid = "%s-req-%d" % (self.stream["stream_id"], frame["frame_id"])
                self.rec.frame_lifecycle("scheduled", frame["frame_id"], t_ns=t_sched,
                                         request_id=rid, scene_id=cur_scene)
                self.counts["scheduled"] += 1

                t_off = clock.now_ns()
                self.rec.frame_lifecycle("offered", frame["frame_id"], t_ns=t_off,
                                         request_id=rid, scene_id=cur_scene,
                                         deadline_ns=t_off + self.deadline_ns)
                self.counts["offered"] += 1
                last_offered = t_off
                if i == self.warmup_frames:
                    t_measure_start = t_off

                with self._lock:
                    self._raise_if_receiver_failed_locked()
                    self._enqueue_locked(frame, rid)

            t_measure_end = self._offer_stop_ns(last_offered, last_step_ns)
            self._drain()
        finally:
            self._stop.set()
            recv.join()

        return {
            "t0_ns": t0,
            "t_measure_start_ns": t_measure_start,
            "t_measure_end_ns": t_measure_end,
            "t_measure_ns": (t_measure_end - t_measure_start)
            if t_measure_start is not None else None,
            "warmup_frames": self.warmup_frames,
            "arrival": self.arrival,
            "deadline_ns": self.deadline_ns,
            "counts": dict(self.counts),
        }

    def _offer_stop_ns(self, last_offered, last_step_ns):
        """窗口右端。

        取 ``最后一帧 t_offered + 一个标称间隔``，而非"停止 offer 的瞬间"——后者会让最后
        一帧只占 0 长度，使 fixed_rate 下 T_measure ≠ N/playback_hz，goodput 系统性偏高。
        saturate 无标称间隔，取停止瞬间。
        """
        if last_offered is None:
            return None
        if last_step_ns is None:
            return clock.now_ns()
        return last_offered + last_step_ns

    def _sleep_until(self, t_ns):
        while True:
            remain = t_ns - clock.now_ns()
            if remain <= 0:
                return
            self._stop.wait(min(remain / 1e9, 0.05))

    def _drain(self):
        """停止 offered 后等在途帧进入终止态；超时者转显式 cancelled，不得从 N_offered 消失。"""
        deadline = clock.now_ns() + int(self.drain_timeout_s * 1e9)
        with self._lock:
            while (self._queue or self._inflight) and clock.now_ns() < deadline:
                self._raise_if_receiver_failed_locked()
                self._pump_locked()
                self._lock.wait(timeout=0.05)
            self._raise_if_receiver_failed_locked()
            for frame, rid in self._queue:
                self.rec.frame_lifecycle("cancelled", frame["frame_id"], request_id=rid,
                                         reason="drain_timeout", queue_name="harness_admit")
                self.counts["cancelled"] += 1
            self._queue.clear()
            for rid, fid in list(self._inflight.items()):
                self.rec.frame_lifecycle("cancelled", fid, request_id=rid,
                                         reason="drain_timeout", queue_name="adapter_inflight")
                self.counts["cancelled"] += 1
            self._inflight.clear()
