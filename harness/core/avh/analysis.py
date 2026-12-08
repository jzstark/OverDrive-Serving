"""M2 的离线分析：相似度、搬运、扰动和两层 what-if。

这里不修改或重放事件；所有结果均可由已有 run 重算。``analytical`` 只报告可
复用的 token/bytes 上限，``stale_output`` 只替换最终输出，二者都不冒充在线加速。
真正把中间 token 送入下游 forward 的结果由 adapter 的 ``functional_replay`` 配置产出。
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import metrics
from .movement import tier_residency, transfer_table


def _window(run_dir):
    summary = json.loads((Path(run_dir) / "run_summary.json").read_text())
    return summary, {k: summary[k] for k in ("t_measure_start_ns", "t_measure_end_ns")}


def run_metrics(run_dir):
    """M2 report 所需的标准离线指标摘要。"""
    summary, window = _window(run_dir)
    df = metrics.load_events(run_dir)
    ft = metrics.frame_table(df)
    h = metrics.headline(ft, window)
    breakdown, breakdown_info = metrics.stage_breakdown(df)
    temporal = summary.get("stream_time_capabilities", {})
    similarity = (similarity_stats(df, Path(run_dir)) if temporal.get("f3_temporal_redundancy")
                  else {"refused": "source time unavailable; F3 temporal similarity is prohibited"})
    return {
        "run_dir": str(run_dir), "headline": h,
        "latency_ns": {name: metrics.percentiles(metrics.durations(ft, window, name))
                       for name in ("offer_lag", "admission_delay", "queue_delay",
                                    "service_time", "ttfa", "e2e_latency")},
        "stage_breakdown": breakdown.to_dict("records"), "stage_breakdown_info": breakdown_info,
        "gpu_idle_ratio": metrics.gpu_idle_ratio(df, window),
        "exploitable_bubble": dict(zip(("ratio", "info"),
                                        metrics.exploitable_bubble_ratio(df, ft, window))),
        "transfers": transfer_stats(df), "tier_residency": tier_residency(df, window),
        "similarity": similarity,
        "energy": energy_summary(df, window), "summary": summary,
    }


def require_source_time(run_dir, purpose):
    summary, _ = _window(run_dir)
    if not summary.get("stream_time_capabilities", {}).get("source_time"):
        raise ValueError(
            "%s 被拒绝：run 的 stream source_time_unavailable；不得产出 staleness、"
            "source Hz、temporal-overlap 或 F3 结论" % purpose
        )


def transfer_stats(df):
    """按 tier-pair 汇总真实 complete transfer；incomplete 单列，绝不补零。"""
    tt = transfer_table(df)
    groups = defaultdict(lambda: {"n": 0, "physical_bytes": 0, "duration_ns": 0,
                                   "with_duration": 0})
    for row in tt.to_dict("records"):
        key = "%s→%s" % (row.get("src_tier"), row.get("dst_tier"))
        g = groups[key]
        g["n"] += 1
        if row.get("complete") and row.get("physical_bytes") is not None:
            g["physical_bytes"] += int(row["physical_bytes"])
        if row.get("complete") and row.get("duration_ns"):
            g["duration_ns"] += int(row["duration_ns"])
            g["with_duration"] += 1
    for g in groups.values():
        g["bytes_per_s"] = (g["physical_bytes"] / (g["duration_ns"] / 1e9)
                              if g["duration_ns"] else None)
    return {"n_transfers": len(tt), "n_incomplete": int((~tt["complete"]).sum()) if len(tt) else 0,
            "by_tier_pair": dict(groups)}


def similarity_stats(df, run_dir):
    """从已落盘 cosine vectors 聚合；无 artifact 时明确 unavailable。"""
    values, coverage = defaultdict(list), defaultdict(lambda: {"complete": 0, "total": 0})
    # D11：从 records 计算，避开 itertuples-over-payload 的 flaky 崩溃。
    etypes = df["event_type"].tolist()
    payloads = df["payload"].tolist()
    for et, p in zip(etypes, payloads):
        if et != "tap_summary" or not isinstance(p, dict):
            continue
        tap = p.get("tap", "unknown")
        coverage[tap]["total"] += 1
        if p.get("coverage") == "complete":
            coverage[tap]["complete"] += 1
        ref = p.get("similarity_ref")
        if ref:
            files = list((Path(run_dir) / "artifacts").glob("**/%s.npy" % ref))
            if files:
                values[tap].extend(np.load(files[0], allow_pickle=False).astype(float).tolist())
    result = {}
    for tap in sorted(set(coverage) | set(values)):
        x = np.asarray(values[tap], dtype=float)
        c = coverage[tap]
        result[tap] = {
            "frame_coverage": c["complete"] / c["total"] if c["total"] else None,
            "n_values": int(x.size), "mean": float(x.mean()) if x.size else None,
            "p50": float(np.quantile(x, .5)) if x.size else None,
            "p90": float(np.quantile(x, .9)) if x.size else None,
            "fraction_ge_0_9": float((x >= .9).mean()) if x.size else None,
        }
    return result


def energy_summary(df, window):
    """NVML 积分只报 run-level 能量；采样不足时拒绝给单帧能耗。"""
    samples = []
    lo, hi = window["t_measure_start_ns"], window["t_measure_end_ns"]
    # D11：从 records 计算，避开 itertuples-over-payload 的 flaky 崩溃。
    etypes = df["event_type"].tolist()
    payloads = df["payload"].tolist()
    tstarts = df["t_start_ns"].tolist()
    for et, p, ts in zip(etypes, payloads, tstarts):
        if et != "counter" or not isinstance(p, dict):
            continue
        if p.get("name") == "nvml_sample" and lo <= ts < hi:
            power = p.get("power_mw")
            if power is not None:
                samples.append((ts, float(power)))
    if len(samples) < 2:
        return {"coverage": "unavailable", "energy_j": None}
    samples.sort()
    joules = sum((a[1] + b[1]) / 2 / 1000 * ((b[0] - a[0]) / 1e9)
                  for a, b in zip(samples, samples[1:]))
    return {"coverage": "run_level", "energy_j": joules, "n_samples": len(samples),
            "note": "未扣 idle baseline；不作单帧时间归因"}


def analytical_upper_bound(run_dir):
    """复用上限：从每请求 cache_event 的 prefill token 与 KV bytes 估计，非性能预测。"""
    df = metrics.load_events(run_dir)
    # D11：从 records 计算（逐列 tolist + 纯 Python），避开 pandas itertuples-over-payload
    # 在大 run 上会触发的 flaky C 级堆损坏。
    etypes = df["event_type"].tolist()
    payloads = df["payload"].tolist()
    cfg, events = None, []
    for et, p in zip(etypes, payloads):
        if et != "counter" or not isinstance(p, dict):
            continue
        if p.get("name") == "cache_config":
            cfg = p
        elif p.get("name") == "cache_event":
            events.append(p)
    tokens = sum(int(p.get("prefill_tokens", 0)) for p in events)
    bpt = (cfg or {}).get("kv_bytes_per_token")
    if not events:
        return {"kind": "analytical_upper_bound", "coverage": "unavailable",
                "reason": "未记录 cache_event；不得把 unavailable 当作零 eligible token"}
    return {"kind": "analytical_upper_bound", "n_requests": len(events),
            "eligible_prefill_tokens": tokens,
            "eligible_kv_bytes": tokens * int(bpt) if bpt else None,
            "assumptions": "假设全部 eligible token 可复用；不包含调度、重算、带宽或输出影响，不能解释为实际加速。"}


def _outputs(run_dir):
    out = {}
    for path in Path(run_dir).glob("events.*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event_type") == "frame_output_ref":
                out[int(event["frame_id"])] = json.loads(
                    (Path(run_dir) / event["payload"]["relative_path"]).read_text(encoding="utf-8"))
    return out


def diff_outputs(left, right):
    """输出差分：文本 exact 与逐点 L2 分列；不是 evaluator 替代品。"""
    a, b = _outputs(left), _outputs(right)
    rows, missing = [], sorted(set(a) ^ set(b))
    for fid in sorted(set(a) & set(b)):
        ta, tb = a[fid].get("text"), b[fid].get("text")
        pa, pb = a[fid].get("trajectory", []), b[fid].get("trajectory", [])
        l2 = [float(np.linalg.norm(np.asarray(x, float) - np.asarray(y, float)))
              for x, y in zip(pa, pb)]
        rows.append({"frame_id": fid, "text_exact": ta == tb, "n_points_left": len(pa),
                     "n_points_right": len(pb), "point_l2_m": l2})
    return {"left": str(left), "right": str(right), "n_common": len(rows),
            "missing_frame_ids": missing, "n_text_mismatch": sum(not r["text_exact"] for r in rows),
            "rows": rows,
            "note": "浮点容差/驾驶指标请用 workload evaluator；本命令只作原始输出诊断。"}


def stale_output_delta(run_dir, lag):
    """C7 stale-output 的不重跑 forward 诊断；明确不称 functional replay。"""
    require_source_time(run_dir, "stale-output")
    outputs = _outputs(run_dir)
    rows = []
    for fid in sorted(outputs):
        old = outputs.get(fid - lag)
        if old is None:
            continue
        now, stale = outputs[fid].get("trajectory", []), old.get("trajectory", [])
        l2 = [float(np.linalg.norm(np.asarray(x, float) - np.asarray(y, float)))
              for x, y in zip(now, stale)]
        rows.append({"frame_id": fid, "stale_frame_id": fid - lag, "point_l2_m": l2})
    return {"kind": "stale_output_evaluation", "lag_frames": lag, "n_pairs": len(rows),
            "rows": rows,
            "warning": "直接替换最终输出，未执行 downstream forward；不是 functional replay，也不产生 headline latency。"}
