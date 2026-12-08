"""JSONL → parquet 汇聚与事件丢失检测（spec §5.4）。

每个进程写自己的 ``events.<proc_id>.jsonl``；run 结束时由 core 汇聚成单个
``events.parquet``。汇聚同时做**两路互相独立的丢失检测**：

1. ``event_seq`` 在每个 proc_id 内应恰为 ``0..N-1``，空洞即丢失；
2. ``events_dropped`` 事件里 SDK 自报的计数。

两者必须一致。任何非零丢失都使该 run 的相关指标失效（§5.4），不能静默继续。
"""

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from avh_sdk.schema import EVENT_FIELDS
from .eventio import iter_jsonl_events

_INT64 = {"pid", "tid", "event_seq", "device_id", "cuda_stream_id", "frame_id",
          "t_start_ns", "t_end_ns"}

PARQUET_SCHEMA = pa.schema(
    [
        pa.field(f, pa.int32() if f == "schema_version"
                 else pa.int64() if f in _INT64
                 else pa.string())
        for f in EVENT_FIELDS
    ]
)


def load_jsonl_events(run_dir):
    """读入 run 目录下所有 per-process jsonl，按 (proc_id, event_seq) 排序。"""
    return list(iter_jsonl_events(run_dir))


def detect_event_loss(rows):
    """逐 proc_id 交叉核对 seq 空洞与 SDK 自报的 events_dropped。"""
    per_proc = {}
    for r in rows:
        st = per_proc.setdefault(
            r["proc_id"], {"seqs": set(), "reported_dropped": 0, "max_seq": -1}
        )
        st["seqs"].add(r["event_seq"])
        st["max_seq"] = max(st["max_seq"], r["event_seq"])
        if r["event_type"] == "events_dropped":
            st["reported_dropped"] = max(
                st["reported_dropped"], r["payload"]["dropped_total"]
            )

    out = {}
    for proc_id, st in per_proc.items():
        expected = st["max_seq"] + 1
        observed = len(st["seqs"])
        gaps = expected - observed
        out[proc_id] = {
            "expected": expected,
            "observed": observed,
            "seq_gaps": gaps,
            "reported_dropped": st["reported_dropped"],
            # SDK 在最后一次 drain 之后可能还有未及汇总的丢弃，故允许自报值略小于空洞数；
            # 反过来自报多于空洞则说明 seq 分配出了问题，必须暴露。
            "consistent": st["reported_dropped"] <= gaps,
        }
    return out


def _to_arrow(rows):
    cols = {f: [] for f in EVENT_FIELDS}
    for r in rows:
        for f in EVENT_FIELDS:
            v = r.get(f)
            if f == "payload":
                v = json.dumps(v, ensure_ascii=False, sort_keys=True)
            cols[f].append(v)
    return pa.table(cols, schema=PARQUET_SCHEMA)


def aggregate_run(run_dir, *, keep_jsonl=True):
    """汇聚为 ``events.parquet``，返回 sanity 摘要。"""
    run_dir = Path(run_dir)
    rows = load_jsonl_events(run_dir)
    loss = detect_event_loss(rows)
    pq.write_table(_to_arrow(rows), run_dir / "events.parquet", compression="zstd")
    if not keep_jsonl:
        for p in run_dir.glob("events.*.jsonl"):
            os.unlink(p)

    total_gaps = sum(v["seq_gaps"] for v in loss.values())
    return {
        "n_events": len(rows),
        "procs": loss,
        "event_loss": total_gaps,
        # §5.4：任何非零丢失都使该 run 的相关指标失效
        "headline_valid": total_gaps == 0 and all(v["consistent"] for v in loss.values()),
    }


def artifact_refs(rows):
    """从事件流中取出所有 artifact 引用。"""
    return [
        r["payload"]
        for r in rows
        if r["event_type"] in ("artifact_ref", "frame_output_ref")
    ]


def verify_artifacts(run_dir, rows):
    """校验全部引用、孤儿文件与 checksum（spec §5.4）。"""
    from avh_sdk.artifacts import hash_file

    run_dir = Path(run_dir)
    refs = artifact_refs(rows)
    referenced, missing, corrupt = set(), [], []
    for ref in refs:
        rel = ref["relative_path"]
        referenced.add(rel)
        path = run_dir / rel
        if not path.exists():
            missing.append(rel)
        elif hash_file(path) != ref["content_hash"]:
            corrupt.append(rel)

    on_disk = {
        str(p.relative_to(run_dir))
        for p in (run_dir / "artifacts").rglob("*")
        if p.is_file()
    } if (run_dir / "artifacts").exists() else set()

    return {
        "n_refs": len(refs),
        "missing": sorted(missing),
        "corrupt": sorted(corrupt),
        "orphans": sorted(on_disk - referenced),
        "ok": not missing and not corrupt,
    }
