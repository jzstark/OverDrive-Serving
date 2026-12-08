"""收尾可安全使用的 JSONL 事件读取器（只依赖 Python 标准库）。"""

import json
from pathlib import Path


def iter_jsonl_events(run_dir):
    """按 ``(proc_id, event_seq)`` 逐条产出事件，不建立整份事件列表。

    每个进程只拥有一个 append-only JSONL，且其 ``event_seq`` 严格递增（schema
    约束）；先读取每个文件首条事件以按 ``proc_id`` 排序，便可与聚合器的顺序一致。
    """
    paths = []
    for path in Path(run_dir).glob("events.*.jsonl"):
        first = None
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    first = json.loads(line)
                    break
        if first is not None:
            paths.append((first["proc_id"], path, first))

    for _proc_id, path, first in sorted(paths, key=lambda x: (x[0], x[1].name)):
        yield first
        skipped_first = False
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if not skipped_first:
                    skipped_first = True
                    continue
                yield json.loads(line)
