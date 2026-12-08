"""有界事件 buffer（spec §5.4）。

铁律：buffer 满时**绝不阻塞被测路径**，改为按声明策略丢弃并计数。``event_seq`` 在
:meth:`Recorder.emit` 里先于入队分配，因此丢弃必然在日志里留下 seq 空洞——空洞数与
``events_dropped`` 计数互为校验，任一非零都使该 run 的相关指标失效。
"""

import itertools
import threading
from collections import deque

#: 丢弃策略。drop_newest 保留已积压的因果链，丢正在到来的突发；drop_oldest 反之。
DROP_POLICIES = ("drop_newest", "drop_oldest")


class BoundedBuffer:
    def __init__(self, capacity, policy="drop_newest"):
        if capacity <= 0:
            raise ValueError("capacity 必须为正")
        if policy not in DROP_POLICIES:
            raise ValueError("未知丢弃策略 %r" % (policy,))
        self.capacity = capacity
        self.policy = policy
        self._q = deque()
        self._lock = threading.Lock()
        self._seq = itertools.count()
        self._dropped = 0

    @property
    def dropped(self):
        """自进程启动以来累计丢弃的事件条数。"""
        with self._lock:
            return self._dropped

    def append(self, event):
        """分配 ``event_seq`` 并入队。返回 False 表示该事件被丢弃。

        seq 分配与入队共用同一把锁，因此 (1) 缓冲/落盘顺序严格等于 seq 顺序，缺失可
        线性扫描发现，崩溃截断的文件也能自证；(2) 被丢弃的事件已消耗 seq，必然留下空洞。
        """
        with self._lock:
            event["event_seq"] = next(self._seq)
            if len(self._q) >= self.capacity:
                if self.policy == "drop_newest":
                    self._dropped += 1
                    return False
                self._q.popleft()
                self._dropped += 1
            self._q.append(event)
            return True

    def drain(self, max_items=None):
        """取出并清空（至多 max_items 条）已缓冲事件。"""
        with self._lock:
            if max_items is None or max_items >= len(self._q):
                out = list(self._q)
                self._q.clear()
                return out
            return [self._q.popleft() for _ in range(max_items)]

    def __len__(self):
        with self._lock:
            return len(self._q)
