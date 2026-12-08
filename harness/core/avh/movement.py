"""Memory-hierarchy data movement 的离线重建（spec §5.5）。

append-only 日志里 ``transfer_start`` / ``transfer_complete`` 是两条独立事件，
本模块按 ``transfer_id`` 合并回一条完整记录，并重建对象生命周期与各 tier 占用。

两条不能让步的规则：

1. **start-only 计 incomplete flow，禁止静默丢弃**——进程崩在搬运中途时，
   悄悄丢掉这条会让"观察到的搬运量"偏小，而这正是要用来排除容量混淆变量的数。
2. **duration 不估造**——只用 (start_ns, complete_ns) 或设备给的 duration_ns。
   两者皆无则 duration_ns 为 None，带宽一并为 None，而不是拿事件落盘时刻硬凑。
"""

#: spec §5.5 的 transfer 记录字段（合并后）。
TRANSFER_COLUMNS = (
    "transfer_id", "flow_id", "phase", "object_id", "object_kind",
    "src_tier", "dst_tier", "logical_bytes", "physical_bytes",
    "enqueue_ns", "start_ns", "complete_ns", "duration_ns",
    "completion_source", "async", "reason", "dtype", "token_count",
    "block_count", "layer_begin", "layer_end",
)

_START_FIELDS = ("flow_id", "object_id", "object_kind", "src_tier", "dst_tier",
                 "logical_bytes", "enqueue_ns", "reason", "async", "dtype",
                 "token_count", "block_count", "layer_begin", "layer_end")
_COMPLETE_FIELDS = ("physical_bytes", "start_ns", "complete_ns", "duration_ns",
                    "completion_source", "io_source")


def transfer_table(df):
    """按 ``transfer_id`` 合并 start/complete，一次搬运一行。

    额外列：``complete``（bool，False 即 incomplete flow）、
    ``queue_wait_ns``（enqueue→start，即 copy-engine/I/O 队列等待，**不算进带宽**）、
    ``bytes_per_s``（用 ``physical_bytes``；缺 duration 或缺字节数时为 None）。
    """
    import pandas as pd

    ev = df[df["event_type"] == "transfer"]
    rows = {}
    for r in ev.itertuples():
        p = r.payload
        tid = p["transfer_id"]
        row = rows.setdefault(tid, {"transfer_id": tid, "complete": False,
                                    "frame_id": r.frame_id, "proc_id": r.proc_id,
                                    "t_complete_event_ns": None})
        if p.get("phase") == "start":
            for k in _START_FIELDS:
                row[k] = p.get(k)
        else:
            row["complete"] = True
            row["t_complete_event_ns"] = r.t_start_ns
            for k in _COMPLETE_FIELDS:
                row[k] = p.get(k)

    for row in rows.values():
        for k in TRANSFER_COLUMNS + ("io_source",):
            row.setdefault(k, None)
        # duration：设备事件优先；否则 host 时钟对；都没有就是 None（不估造）
        if row["duration_ns"] is None and None not in (row["start_ns"], row["complete_ns"]):
            row["duration_ns"] = row["complete_ns"] - row["start_ns"]
        row["queue_wait_ns"] = (
            row["start_ns"] - row["enqueue_ns"]
            if None not in (row["start_ns"], row["enqueue_ns"]) else None
        )
        nbytes = row["physical_bytes"]
        row["bytes_per_s"] = (
            nbytes / (row["duration_ns"] / 1e9)
            if nbytes is not None and row["duration_ns"] else None
        )
    out = pd.DataFrame(list(rows.values()))
    return out.sort_values("transfer_id").reset_index(drop=True) if len(out) else out


def incomplete_flows(tt):
    """start 了却没有 complete 的搬运。非空即 sanity failure（spec §5.5）。"""
    return tt[~tt["complete"]] if len(tt) else tt


def flow_table(tt):
    """按 ``flow_id`` 聚合多腿搬运。

    GPU→CPU→NVMe 是两条 leg 一个 flow：``path`` 给出 tier 链，``complete`` 要求
    每一腿都完成，``duration_ns`` 是各腿之和（腿间可能有间隔，故不等于墙钟跨度）。
    """
    import pandas as pd

    if not len(tt):
        return tt
    rows = []
    for flow_id, g in tt.groupby("flow_id"):
        g = g.sort_values("enqueue_ns")
        tiers = list(g["src_tier"]) + [g["dst_tier"].iloc[-1]]
        path = [t for i, t in enumerate(tiers) if i == 0 or t != tiers[i - 1]]
        durs = g["duration_ns"].dropna()
        rows.append({
            "flow_id": flow_id,
            "n_legs": len(g),
            "path": "→".join(path),
            "object_id": g["object_id"].iloc[0],
            "object_kind": g["object_kind"].iloc[0],
            "logical_bytes": g["logical_bytes"].iloc[0],
            "physical_bytes": g["physical_bytes"].sum(min_count=1),
            "complete": bool(g["complete"].all()),
            "duration_ns": int(durs.sum()) if len(durs) == len(g) else None,
        })
    return pd.DataFrame(rows).sort_values("flow_id").reset_index(drop=True)


# ---- 对象生命周期与 tier 占用 --------------------------------------------

#: 合法的状态推进，**按 (object_id, tier) 各自演进**。
#:
#: 一个参与 tiering 的对象天然会在多个 tier 上各有一条序列：HBM 上
#: allocate→resident→evict→resident→free，同时 NVMe 上 resident→free。把三条串成
#: 一条来判合法性，结果是每个真正被搬运的对象都成"非法"，这个 check 就废了。
#:
#: ``None → resident`` 合法：对象靠搬运抵达新 tier 时不会再走一次 allocate。
_LEGAL_NEXT = {
    None: {"allocate", "resident"},
    "allocate": {"resident", "free"},
    "resident": {"resident", "evict", "free"},
    "evict": {"resident", "allocate", "free"},
    "free": {"allocate", "resident"},
}

#: 不再占用该 tier 的终态。``evict`` 与 ``free`` 都算腾空。
_RELEASED = {"evict", "free"}


def object_lifecycle(df):
    """按 ``(object_id, tier)`` 重建状态序列。

    一行一 (对象, 层级)：``states`` 序列、``final_state``、``leaked``（该 tier 上
    最终既没 evict 也没 free）、``illegal_transitions``。
    spec §5.5：生命周期不完整计 sanity failure。
    """
    import pandas as pd

    ev = df[df["event_type"] == "object_state"]
    seq = {}
    for r in ev.sort_values(["t_start_ns", "event_seq"]).itertuples():
        p = r.payload
        seq.setdefault((p["object_id"], p.get("tier")), []).append(
            (r.t_start_ns, p["state"], p.get("object_kind"))
        )
    rows = []
    for (oid, tier), items in seq.items():
        prev, illegal = None, []
        for t, state, _kind in items:
            if state not in _LEGAL_NEXT[prev]:
                illegal.append("%s→%s@%d" % (prev, state, t))
            prev = state
        rows.append({
            "object_id": oid,
            "tier": tier,
            "object_kind": items[0][2],
            "n_events": len(items),
            "states": "→".join(x[1] for x in items),
            "first_ns": items[0][0],
            "last_ns": items[-1][0],
            "final_state": prev,
            "leaked": prev not in _RELEASED,
            "illegal_transitions": illegal,
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["object_id", "tier"]).reset_index(drop=True) if len(out) else out


def lifecycle_sanity(ol):
    """对象生命周期的 run 级判据（spec §5.5：不完整即 sanity failure）。"""
    if not len(ol):
        return {"n_object_tiers": 0, "n_leaked": 0, "n_illegal": 0, "ok": True}
    n_illegal = int(ol["illegal_transitions"].map(len).sum())
    n_leaked = int(ol["leaked"].sum())
    return {
        "n_object_tiers": len(ol),
        "n_objects": int(ol["object_id"].nunique()),
        "n_leaked": n_leaked,
        "n_illegal": n_illegal,
        "leaked_examples": list(ol[ol["leaked"]]["object_id"].head(5)),
        "ok": n_leaked == 0 and n_illegal == 0,
    }


def tier_residency(df, window):
    """各 tier 在测量窗内的占用：峰值字节与 byte-seconds。

    ``resident`` 打开占用，``evict``/``free`` 关闭。窗口起点前已 resident 的对象
    计入初始占用——否则长驻的 weights 会凭空消失。
    """
    lo, hi = window["t_measure_start_ns"], window["t_measure_end_ns"]
    ev = df[df["event_type"] == "object_state"].sort_values(["t_start_ns", "event_seq"])
    live = {}          # (object_id) -> (tier, bytes)
    per_tier = {}      # tier -> {"cur", "peak", "byte_ns", "last_t"}

    def _touch(tier, t):
        s = per_tier.setdefault(tier, {"cur": 0, "peak": 0, "byte_ns": 0.0, "last_t": lo})
        if t > s["last_t"]:
            s["byte_ns"] += s["cur"] * (min(t, hi) - max(s["last_t"], lo))
            s["last_t"] = t
        return s

    for r in ev.itertuples():
        p = r.payload
        if r.t_start_ns >= hi:
            break
        t = max(r.t_start_ns, lo)
        oid, state, tier = p["object_id"], p["state"], p.get("tier")
        nbytes = p.get("physical_bytes") or p.get("logical_bytes") or 0
        if state == "resident":
            if oid in live:
                old_tier, old_b = live[oid]
                s = _touch(old_tier, t)
                s["cur"] -= old_b
            s = _touch(tier, t)
            s["cur"] += nbytes
            s["peak"] = max(s["peak"], s["cur"])
            live[oid] = (tier, nbytes)
        elif state in ("evict", "free") and oid in live:
            old_tier, old_b = live.pop(oid)
            s = _touch(old_tier, t)
            s["cur"] -= old_b

    out = {}
    for tier, s in per_tier.items():
        s["byte_ns"] += s["cur"] * (hi - max(s["last_t"], lo))
        out[tier] = {"peak_bytes": s["peak"], "end_bytes": s["cur"],
                     "byte_seconds": s["byte_ns"] / 1e9}
    return out


def _dataframe_rows(df):
    """兼容离线 report 调用；收尾路径直接把 JSONL iterator 传给汇总函数。"""
    def column(name):
        return df[name].tolist() if name in df else [None] * len(df)

    return (dict(zip(("event_type", "payload", "span_id", "t_end_ns", "t_start_ns", "event_seq"), row))
            for row in zip(column("event_type"), column("payload"), column("span_id"),
                           column("t_end_ns"), column("t_start_ns"), column("event_seq")))


def summarize_event_rows(rows):
    """单次流式扫描事件，返回 ``(observability_coverage, cache_summary)``。

    这是收尾的无 pandas/pyarrow 路径。它与下面公开的 DataFrame wrappers 共用同一
    计算口径，避免两条摘要实现随时间漂移。
    """
    cfg, cache_events = [], []
    trows, seq, timed_span_ids, gpu_spans, inst = {}, {}, set(), [], {}
    for row in rows:
        et, p = row.get("event_type"), row.get("payload")
        span_id = row.get("span_id")
        t_start, t_end, event_seq = row.get("t_start_ns"), row.get("t_end_ns"), row.get("event_seq")
        if et == "counter" and isinstance(p, dict):
            if p.get("name") == "cache_config":
                cfg.append(p)
            elif p.get("name") == "cache_event":
                cache_events.append(p)
            if p.get("name") == "gpu_active_ns" and span_id:
                timed_span_ids.add(span_id)
        elif et == "transfer" and isinstance(p, dict):
            transfer = trows.setdefault(p["transfer_id"], {
                "complete": False, "src": None, "dst": None, "object_kind": None,
                "io_source": None, "completion_source": None,
            })
            if p.get("phase") == "start":
                transfer["src"], transfer["dst"] = p.get("src_tier"), p.get("dst_tier")
                transfer["object_kind"] = p.get("object_kind")
            else:
                transfer["complete"] = True
                transfer["io_source"] = p.get("io_source")
                transfer["completion_source"] = p.get("completion_source")
        elif et == "object_state" and isinstance(p, dict):
            seq.setdefault((p["object_id"], p.get("tier")), []).append(
                (t_start, event_seq, p["state"]))
        elif et == "span" and t_end is not None and t_end == t_end and isinstance(p, dict) \
                and p.get("gpu_pending"):
            gpu_spans.append(span_id)
        elif et == "stage_lifecycle" and isinstance(p, dict):
            stage = inst.setdefault(p["stage_instance_id"], {
                "rc": None, "ready": None, "started": None,
            })
            if p.get("resource_class"):
                stage["rc"] = p["resource_class"]
            state = p["state"]
            if state in ("ready", "started") and stage[state] is None:
                stage[state] = t_start

    if not cfg and not cache_events:
        cache = {"coverage": "unavailable",
                 "note": "未观测到 cache 事件——不得据此推断 backend 无 cache"}
    else:
        hit = sum(int(event.get("hit_tokens", 0)) for event in cache_events)
        miss = sum(int(event.get("miss_tokens", 0)) for event in cache_events)
        total = hit + miss
        conf = cfg[0] if cfg else {}
        cache = {
            "coverage": "complete", "backend": conf.get("backend"),
            "prefix_cache": conf.get("prefix_cache"),
            "cross_request_reuse": conf.get("cross_request_reuse"),
            "n_requests": len(cache_events), "hit_tokens": hit, "miss_tokens": miss,
            "hit_rate": round(hit / total, 6) if total else None,
            "kv_bytes_per_token": conf.get("kv_bytes_per_token"),
        }

    n_tt = len(trows)
    n_inc = sum(1 for transfer in trows.values() if not transfer["complete"])
    tier_pairs = sorted({"%s→%s" % (transfer["src"], transfer["dst"])
                         for transfer in trows.values()}) if n_tt else []
    object_kinds = (sorted({transfer["object_kind"] for transfer in trows.values()
                            if transfer["object_kind"] is not None}) if n_tt else [])
    io_sources = (sorted({transfer["io_source"] for transfer in trows.values()
                         if transfer["io_source"] is not None}) if n_tt else [])
    completion_sources = (sorted({transfer["completion_source"] for transfer in trows.values()
                                  if transfer["completion_source"] is not None}) if n_tt else [])

    n_illegal, leaked, objects = 0, [], set()
    for key, items in seq.items():
        items.sort()
        objects.add(key[0])
        prev = None
        for _ts, _event_seq, state in items:
            if state not in _LEGAL_NEXT[prev]:
                n_illegal += 1
            prev = state
        if prev not in _RELEASED:
            leaked.append(key)
    if not seq:
        life = {"n_object_tiers": 0, "n_leaked": 0, "n_illegal": 0, "ok": True}
    else:
        life = {"n_object_tiers": len(seq), "n_objects": len(objects),
                "n_leaked": len(leaked), "n_illegal": n_illegal,
                "leaked_examples": [oid for oid, _tier in sorted(leaked)][:5],
                "ok": len(leaked) == 0 and n_illegal == 0}

    started = [stage for stage in inst.values()
               if stage["rc"] == "gpu" and stage["started"] is not None]
    n_gpu_inst = sum(1 for stage in inst.values() if stage["rc"] == "gpu")
    ready_cov = (1.0 if not started else
                 sum(1 for stage in started if stage["ready"] is not None) / len(started))

    def _cov(ok, any_):
        return "complete" if ok else ("partial" if any_ else "unavailable")

    coverage = {
        "transfer": {
            "n": n_tt, "n_incomplete": n_inc, "coverage": _cov(n_tt and not n_inc, n_tt),
            "tier_pairs": tier_pairs, "object_kinds": object_kinds, "io_sources": io_sources,
            "completion_sources": completion_sources,
            "claim": ("已观察到 %d 条搬运" % n_tt if n_tt
                      else "未在已覆盖路径观察到搬运——不得据此推断实际为零"),
        },
        "object_lifecycle": {**life, "coverage": _cov(life["ok"], life["n_object_tiers"])},
        "cuda_event": {
            "n_gpu_spans": len(gpu_spans),
            "n_timed": sum(1 for span_id in gpu_spans if span_id in timed_span_ids),
            "coverage": _cov(len(gpu_spans) and all(span_id in timed_span_ids for span_id in gpu_spans),
                             sum(1 for span_id in gpu_spans if span_id in timed_span_ids)),
        },
        "stage_ready": {
            "n_gpu_stage_instances": n_gpu_inst, "coverage_ratio": ready_cov,
            "coverage": _cov(n_gpu_inst and ready_cov >= 1.0, n_gpu_inst),
            "note": ("exploitable_bubble_ratio 可算" if n_gpu_inst and ready_cov >= 1.0
                     else "ready 时刻不完整，只能报 gpu_idle_ratio"),
        },
    }
    return coverage, cache


def cache_summary(df):
    """prefix/multimodal cache 命中/未命中汇总（M1b 验收④）。"""
    return summarize_event_rows(_dataframe_rows(df))[1]
def observability_coverage(df, window=None):
    """每个 run 的探针 coverage 汇总（spec §5.5 最后一条、M0b 验收⑤）。

    spec 的原话是：没有 offload 且 coverage complete 时才可报告 "zero observed
    transfer"；partial/unavailable 时只能说 "未在已覆盖路径观察到"，**禁止推断实际为零**。
    这个判断需要一个地方把各探针的覆盖情况摆在一起，就是本函数。
    """
    return summarize_event_rows(_dataframe_rows(df))[0]
