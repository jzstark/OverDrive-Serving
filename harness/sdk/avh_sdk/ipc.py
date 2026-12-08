"""harness core ↔ workload 进程的 IPC（spec §4.3）。

传输用 ``AF_UNIX`` + ``SOCK_SEQPACKET``：内核保留消息边界，因此无需自己做长度前缀
分帧，且是全双工——**提交与结果完全解耦**，允许多个 outstanding request。这正是 spec
禁止单个 REQ/REP socket 承载 frame 的原因（会把 vLLM continuous batching 人为串行化）。

控制通道与数据通道各用一条 socket：控制面的 setup（要加载模型，可达分钟级）不能
head-of-line 阻塞数据面。

图像不过 IPC——只传路径（spec §3.1）。单条消息上限 64KiB。
"""

import json
import os
import socket
import threading

from . import clock

#: 单条消息上限。FrameInput 序列化后应 <10KB（spec §4.3）。
MAX_MSG_BYTES = 1 << 16


class MessageTooLarge(ValueError):
    pass


class Endpoint:
    """一条已连接的 SEQPACKET 通道。``send`` 线程安全，``recv`` 应由单一读线程调用。"""

    def __init__(self, sock):
        self._sock = sock
        self._send_lock = threading.Lock()

    @classmethod
    def connect(cls, path):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        s.connect(str(path))
        return cls(s)

    def send(self, msg):
        data = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        if len(data) > MAX_MSG_BYTES:
            raise MessageTooLarge(
                "消息 %d 字节，超过 %d 上限；大对象走 artifact store，图像只传路径"
                % (len(data), MAX_MSG_BYTES)
            )
        with self._send_lock:
            self._sock.send(data)

    def recv(self, timeout=None):
        """收一条消息。对端关闭返回 None；超时抛 ``socket.timeout``。"""
        self._sock.settimeout(timeout)
        data, _anc, flags, _addr = self._sock.recvmsg(MAX_MSG_BYTES)
        if flags & socket.MSG_TRUNC:
            raise MessageTooLarge("收到被截断的消息——发送方绕过了 MAX_MSG_BYTES 检查")
        if not data:
            return None
        return json.loads(data.decode("utf-8"))

    def close(self):
        try:
            self._sock.close()
        except OSError:
            pass


class Listener:
    def __init__(self, path, backlog=4):
        self.path = str(path)
        if os.path.exists(self.path):
            os.unlink(self.path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._sock.bind(self.path)
        self._sock.listen(backlog)

    def accept(self, timeout=None):
        self._sock.settimeout(timeout)
        conn, _ = self._sock.accept()
        return Endpoint(conn)

    def close(self):
        try:
            self._sock.close()
        finally:
            if os.path.exists(self.path):
                os.unlink(self.path)


# ---- 时钟握手（spec §4.3：四时间戳，RTT/2 作不确定度上界） -------------------


def handshake_serve(msg, endpoint):
    """被测进程侧：收到 ``ping`` 立刻回 ``pong``，带 t2/t3。返回 True 表示已处理。"""
    if msg.get("type") != "ping":
        return False
    t2 = clock.now_ns()
    endpoint.send({"type": "pong", "t1_ns": msg["t1_ns"], "t2_ns": t2, "t3_ns": clock.now_ns()})
    return True


def handshake_measure(endpoint, timeout=5.0):
    """core 侧：发 ping、收 pong，返回 offset 与不确定度。

    单机两端同为 ``CLOCK_MONOTONIC_RAW``，offset 应在噪声量级；本握手按 spec §1 只用于
    **验证偏差/漂移**，不用于校正时间戳。
    """
    t1 = clock.now_ns()
    endpoint.send({"type": "ping", "t1_ns": t1})
    while True:
        msg = endpoint.recv(timeout=timeout)
        if msg is None:
            raise ConnectionError("时钟握手时对端已关闭")
        if msg.get("type") == "pong" and msg.get("t1_ns") == t1:
            break
    t4 = clock.now_ns()
    t2, t3 = msg["t2_ns"], msg["t3_ns"]
    rtt = (t4 - t1) - (t3 - t2)
    return {
        "t1_ns": t1,
        "t2_ns": t2,
        "t3_ns": t3,
        "t4_ns": t4,
        "rtt_ns": rtt,
        "offset_ns": ((t2 - t1) + (t3 - t4)) // 2,
        "uncertainty_ns": rtt // 2,
        "clock_domain": clock.CLOCK_DOMAIN,
    }
