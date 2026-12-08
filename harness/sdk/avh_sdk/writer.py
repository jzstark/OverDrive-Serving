"""per-process JSONL 事件写出（spec §4.3 事件通道 / §5.4）。

事件不走网络：每个进程写自己的 ``events.<proc_role>.<proc_id>.jsonl``，run 结束后由
core 汇聚转 parquet。后台线程批量 append，**热路径不 fsync**，只在 close 时落盘。
"""

import json
import os
import threading

from .schema import EVENT_FIELDS


def _to_line(event):
    row = [event.get(f) for f in EVENT_FIELDS]
    return json.dumps(dict(zip(EVENT_FIELDS, row)), ensure_ascii=False, default=str)


class JsonlWriter:
    """后台 drain 线程。``on_flush`` 在每轮 drain 之后调用，供 Recorder 补发
    ``events_dropped`` 汇总事件（此时 buffer 刚腾空，汇总事件不会自己被丢掉）。"""

    def __init__(self, path, buffer, flush_interval_s=0.1, on_flush=None):
        self.path = str(path)
        self.buffer = buffer
        self.flush_interval_s = flush_interval_s
        self.on_flush = on_flush
        self._fh = None
        self._stop = threading.Event()
        self._thread = None
        self.events_written = 0

    def start(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._fh = open(self.path, "a", buffering=1 << 20, encoding="utf-8")
        self._thread = threading.Thread(
            target=self._run, name="avh-writer", daemon=True
        )
        self._thread.start()
        return self

    def _flush_once(self):
        events = self.buffer.drain()
        if events:
            self._fh.write("".join(_to_line(e) + "\n" for e in events))
            self.events_written += len(events)
        if self.on_flush is not None:
            self.on_flush()

    def _run(self):
        while not self._stop.wait(self.flush_interval_s):
            self._flush_once()

    def close(self):
        """停线程 → 最后一次 drain → fsync。幂等。"""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._flush_once()
        self._flush_once()  # on_flush 可能补发事件，再取一轮
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        self._thread = None
