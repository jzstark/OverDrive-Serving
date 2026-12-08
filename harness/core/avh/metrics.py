"""指标查询库（spec §3.3 / §6）。

指标一律是**对事件日志的离线查询**，运行时不算任何指标。函数签名以 parquet 读出的
DataFrame 为输入，因此换一个问题不需要重跑实验。

两条必须时刻分清的红线：

1. ``goodput@D`` 是 **frames/s**、``attainment@D`` 是 **%**，分母不同，永不混用；
2. ``gpu_idle_ratio`` 只说"GPU 没在跑 kernel"；``exploitable_bubble_ratio`` 还要求
   同一时刻**至少有一个 GPU stage 已经 ready**。缺少完整 stage-ready coverage 时，
   后者拒绝计算并返回 None，绝不退化成前者。
"""

import json

import pandas as pd
import pyarrow.parquet as pq

from . import intervals as iv

#: frame lifecycle 状态 → 帧表列名
_TS_COL = {
    "scheduled": "t_scheduled_ns",
    "offered": "t_offered_ns",
    "admitted": "t_admitted_ns",
    "started": "t_started_ns",
    "first_output": "t_first_output_ns",
    "output_ready": "t_output_ready_ns",
    "completed": "t_completed_ns",
    "dropped": "t_dropped_ns",
    "cancelled": "t_cancelled_ns",
}


def load_events(run_dir_or_parquet):
    """读 events.parquet，payload 解析成 dict。"""
    path = str(run_dir_or_parquet)
    if not path.endswith(".parquet"):
        path = path.rstrip("/") + "/events.parquet"
    df = pq.read_table(path).to_pandas()
    df["payload"] = df["payload"].map(lambda s: json.loads(s) if s else {})
    return df


def frame_table(df):
    """把 frame_lifecycle 事件透视成一帧一行（spec §3.3 的 t_* 字段）。"""
    lc = df[df["event_type"] == "frame_lifecycle"]
    rows = {}
    for r in lc.itertuples():
        state = r.payload["state"]
        row = rows.setdefault(r.frame_id, {"frame_id": r.frame_id})
        col = _TS_COL[state]
        # 同一状态重复出现取最早一次：状态是"首次到达"的语义
        if col not in row:
            row[col] = r.t_start_ns
        if "deadline_ns" in r.payload:
            row["deadline_ns"] = r.payload["deadline_ns"]
        if state in ("dropped", "cancelled"):
            row["terminal_state"] = state
            row["reason"] = r.payload.get("reason")
            row["queue_name"] = r.payload.get("queue_name")
        elif state == "completed":
            row["terminal_state"] = "completed"
    ft = pd.DataFrame(list(rows.values()))
    for col in list(_TS_COL.values()) + ["deadline_ns"]:
        if col not in ft.columns:
            ft[col] = pd.NA
    if "terminal_state" not in ft.columns:
        ft["terminal_state"] = pd.NA
    return ft.sort_values("frame_id").reset_index(drop=True)


def in_window(ft, window):
    """``N_offered`` 只包含 t_offered 落在 [start, end) 内的帧（spec §3.3）。"""
    lo, hi = window["t_measure_start_ns"], window["t_measure_end_ns"]
    return ft[(ft["t_offered_ns"] >= lo) & (ft["t_offered_ns"] < hi)]


def headline(ft, window, deadline_ns=None):
    """§3.3 的全部 headline 指标。

    ``deadline_ns=None`` 时用每帧 offered 事件里记录的 deadline；给定值则按该 D 重算
    （{100,250,500}ms 扫描档就是这么来的），**不需要重跑实验**。
    """
    w = in_window(ft, window)
    n_offered = len(w)
    t_measure_s = (window["t_measure_end_ns"] - window["t_measure_start_ns"]) / 1e9

    completed = w[w["terminal_state"] == "completed"]
    e2e = (completed["t_completed_ns"] - completed["t_offered_ns"]).astype("int64")
    d = (
        pd.Series([deadline_ns] * len(completed), index=completed.index)
        if deadline_ns is not None
        else (completed["deadline_ns"] - completed["t_offered_ns"]).astype("int64")
    )
    # 窗口尾部的帧即使在 t_measure_end 之后完成，只要满足自身 deadline 仍计入 N_on_time
    n_on_time = int((e2e <= d).sum())

    n_dropped = int((w["terminal_state"] == "dropped").sum())
    n_cancelled = int((w["terminal_state"] == "cancelled").sum())

    return {
        "n_scheduled": int(w["t_scheduled_ns"].notna().sum()),
        "n_offered": n_offered,
        "n_completed": len(completed),
        "n_on_time": n_on_time,
        "n_dropped": n_dropped,
        "n_cancelled": n_cancelled,
        "t_measure_s": t_measure_s,
        # 单位不同，永不混用：goodput 是 frames/s，attainment 是比例
        "goodput_fps": n_on_time / t_measure_s if t_measure_s else None,
        "attainment": n_on_time / n_offered if n_offered else None,
        "drop_rate": n_dropped / n_offered if n_offered else None,
        "cancel_rate": n_cancelled / n_offered if n_offered else None,
        "realized_offer_rate_fps": n_offered / t_measure_s if t_measure_s else None,
        "deadline_ns": deadline_ns,
    }


_DURATIONS = {
    "offer_lag": ("t_scheduled_ns", "t_offered_ns"),
    "admission_delay": ("t_offered_ns", "t_admitted_ns"),
    "queue_delay": ("t_admitted_ns", "t_started_ns"),
    "service_time": ("t_started_ns", "t_completed_ns"),
    "ttfa": ("t_offered_ns", "t_first_output_ns"),
    "e2e_latency": ("t_offered_ns", "t_completed_ns"),
}


def durations(ft, window, name):
    """§3.3 的各段时长（ns）。

    latency 分位数包含**所有** completed frame（含 late completion）；
    dropped/cancelled 不进分布，但它们已经在 headline 里压低了 goodput 与 attainment。
    """
    a, b = _DURATIONS[name]
    w = in_window(ft, window)
    s = (w[b] - w[a]).dropna()
    return s.astype("int64").sort_values().reset_index(drop=True)


def percentiles(series, qs=(0.5, 0.9, 0.99)):
    if len(series) == 0:
        return {("p%g" % (q * 100)): None for q in qs}
    return {("p%g" % (q * 100)): float(series.quantile(q)) for q in qs}


# ---- GPU 占用与气泡 -------------------------------------------------------


def stage_instances(df, resource_class=None):
    """把 stage_lifecycle 事件聚成 stage 实例：{id, stage, resource_class, ready, started, completed}。"""
    sl = df[df["event_type"] == "stage_lifecycle"]
    inst = {}
    for r in sl.itertuples():
        p = r.payload
        it = inst.setdefault(
            p["stage_instance_id"],
            {"stage": r.stage, "frame_id": r.frame_id, "resource_class": None,
             "ready": None, "started": None, "completed": None, "transitions": []},
        )
        if p.get("resource_class"):
            it["resource_class"] = p["resource_class"]
        state = p["state"]
        it["transitions"].append((r.t_start_ns, state))
        if state in ("ready", "started", "completed") and it[state] is None:
            it[state] = r.t_start_ns
    if resource_class is not None:
        inst = {k: v for k, v in inst.items() if v["resource_class"] == resource_class}
    return inst


def stage_ready_coverage(inst):
    """已 started 的 stage 实例中，有多少条带上了 ready 状态。

    exploitable bubble 的前提。coverage < 1 意味着 ready 时刻不完整，
    此时**不得**从 GPU idle 反推气泡（spec §4.2 / §6）。
    """
    started = [v for v in inst.values() if v["started"] is not None]
    if not started:
        return 1.0
    return sum(1 for v in started if v["ready"] is not None) / len(started)


def ready_pending_intervals(inst):
    """"已 ready 但还没开跑"的区间。

    ``blocked`` 会关掉一个已打开的 ready 区间——依赖/数据没到位的 stage 即使 GPU 空着
    也跑不了，把它算进可利用气泡就是虚报（spec §4.2 要求 blocked 必须带 reason，
    正是为了让这段时间能被剔出去）。
    """
    out = []
    for v in inst.values():
        open_at = None
        for t, state in sorted(v["transitions"]):
            if state == "ready" and open_at is None:
                open_at = t
            elif state in ("blocked", "started", "cancelled", "completed"):
                if open_at is not None:
                    out.append((open_at, t))
                    open_at = None
    return out


def busy_intervals(inst):
    return [(v["started"], v["completed"]) for v in inst.values()
            if v["started"] is not None and v["completed"] is not None]


def gpu_idle_ratio(df, window, resource_class="gpu"):
    """测量窗内 GPU 上没有 stage 在跑的时间占比。只描述空闲，**不声称可利用**。"""
    lo, hi = window["t_measure_start_ns"], window["t_measure_end_ns"]
    busy = iv.clip(busy_intervals(stage_instances(df, resource_class)), lo, hi)
    span = hi - lo
    return (span - iv.total(busy)) / span if span else None


def exploitable_bubble_ratio(df, ft, window, resource_class="gpu"):
    """分子 = GPU idle **且**至少一个 GPU stage 已 ready；分母 = 存在 in-flight frame 的时间。

    返回 ``(ratio, info)``；``ratio`` 为 None 表示因 stage-ready coverage 不完整而
    **拒绝计算**——此时只能报 ``gpu_idle_ratio``。
    """
    lo, hi = window["t_measure_start_ns"], window["t_measure_end_ns"]
    inst = stage_instances(df, resource_class)
    coverage = stage_ready_coverage(inst)
    info = {"coverage": coverage, "resource_class": resource_class}
    if coverage < 1.0:
        info["refused"] = (
            "stage-ready coverage=%.3f < 1；缺完整 ready 时刻，不得从 GPU idle 反推气泡"
            % coverage
        )
        return None, info

    idle = iv.complement(busy_intervals(inst), lo, hi)
    ready_pending = iv.clip(ready_pending_intervals(inst), lo, hi)
    w = in_window(ft, window)
    inflight = iv.clip(
        [(r.t_admitted_ns, r.t_completed_ns) for r in w.itertuples()
         if pd.notna(r.t_admitted_ns) and pd.notna(r.t_completed_ns)],
        lo, hi,
    )
    num = iv.total(iv.intersect(iv.intersect(idle, ready_pending), inflight))
    den = iv.total(inflight)
    info.update({"numerator_ns": num, "denominator_ns": den,
                 "gpu_idle_ns": iv.total(idle)})
    return (num / den if den else None), info


# ---- sanity ---------------------------------------------------------------


def sanity(df, ft, window):
    """run 级 sanity（spec §3.1/§5.4）：任何一条为 False 都使 headline 数字无效。"""
    lo, hi = window["t_measure_start_ns"], window["t_measure_end_ns"]
    rnr = df[(df["event_type"] == "replay_not_ready")
             & (df["t_start_ns"] >= lo) & (df["t_start_ns"] < hi)]
    w = in_window(ft, window)
    terminal = w["terminal_state"].notna().sum()
    return {
        "replay_not_ready_in_window": int(len(rnr)),
        "events_dropped": int((df["event_type"] == "events_dropped").sum()),
        "frames_without_terminal_state": int(len(w) - terminal),
        "headline_valid": bool(
            len(rnr) == 0
            and (df["event_type"] == "events_dropped").sum() == 0
            and len(w) == terminal
        ),
    }


# ---- stage breakdown（spec §4.4 四种时间口径） ----------------------------


def span_table(df):
    """把 ``span`` 事件整理成一行一 span，并把 ``gpu_active_ns`` counter 按
    ``span_id`` 接上（cuda_span 的 host 条与 device 条共用 span_id）。"""
    sp = df[(df["event_type"] == "span") & df["t_end_ns"].notna()]
    gpu = {}
    for r in df[df["event_type"] == "counter"].itertuples():
        if r.payload.get("name") == "gpu_active_ns" and r.span_id:
            gpu[r.span_id] = gpu.get(r.span_id, 0) + r.payload["value"]
    rows = []
    for r in sp.itertuples():
        rows.append({
            "span_id": r.span_id,
            "parent_span_id": r.parent_span_id,
            "frame_id": r.frame_id,
            "stage": r.stage,
            "t_start_ns": r.t_start_ns,
            "t_end_ns": r.t_end_ns,
            "host_inclusive_ns": r.t_end_ns - r.t_start_ns,
            "gpu_active_ns": gpu.get(r.span_id),
            "clock_kind": r.payload.get("clock_kind", "host"),
            "gpu_pending": bool(r.payload.get("gpu_pending", False)),
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["t_start_ns", "span_id"]).reset_index(drop=True) if len(out) else out


def _exclusive_intervals(st):
    """每个 span 减去其直接子 span 覆盖的区间。"""
    children = {}
    for r in st.itertuples():
        if r.parent_span_id:
            children.setdefault(r.parent_span_id, []).append((r.t_start_ns, r.t_end_ns))
    return {r.span_id: iv.subtract([(r.t_start_ns, r.t_end_ns)],
                                   children.get(r.span_id, []))
            for r in st.itertuples()}


def _apportion_concurrency(excl_by_span, stage_of):
    """并发运行时按瞬时并发度均摊墙钟。

    两个各 10ms 的 stage 重叠 5ms，墙钟只走了 15ms 而不是 20ms。重叠那 5ms 由
    两者各分 2.5ms，于是**各 stage 的 critical-path 贡献之和恒等于墙钟并集**，
    绝不会堆成超过 100%（spec §4.4：禁止把重叠 stage 直接堆成 100%）。

    返回 ``(per_stage_ns, union_ns)``。
    """
    deltas = []                     # 扫描线：O(n log n)，别写成逐段扫全表的 O(n²)
    for sid, ivs in excl_by_span.items():
        for a, b in ivs:
            deltas.append((a, +1, stage_of[sid]))
            deltas.append((b, -1, stage_of[sid]))
    deltas.sort(key=lambda x: x[0])

    per_stage, union, active, k, i, n = {}, 0, {}, 0, 0, len(deltas)
    while i < n:
        t = deltas[i][0]
        while i < n and deltas[i][0] == t:
            _, d, stage = deltas[i]
            active[stage] = active.get(stage, 0) + d
            k += d
            i += 1
        if i >= n or k == 0:
            continue
        dt = deltas[i][0] - t
        union += dt
        for stage, cnt in active.items():
            if cnt:
                per_stage[stage] = per_stage.get(stage, 0.0) + dt * cnt / k
    return per_stage, union


def stage_breakdown(df, frame_id=None):
    """四种口径分列（spec §4.4）。

    | 口径 | 含义 |
    |---|---|
    | ``host_inclusive_ns`` | span 墙钟，含嵌套子 span。异步重叠时**之和可以大于 e2e** |
    | ``host_exclusive_ns`` | 减去子 span 后的自身耗时 |
    | ``gpu_active_ns`` | CUDA event 给的 device 执行时长，**不是 host span** |
    | ``critical_path_ns`` | 按瞬时并发度均摊的墙钟贡献，**之和恒等于墙钟并集** |

    ``gpu_active_ns`` 为 None 表示该 stage 没有一条 device 时长——此时**不许**
    拿 host_inclusive 顶替，它只是 launch 边界。
    """
    st = span_table(df)
    if frame_id is not None and len(st):
        st = st[st["frame_id"] == frame_id]
    if not len(st):
        return pd.DataFrame(), {"union_ns": 0, "n_spans": 0}

    excl = _exclusive_intervals(st)
    stage_of = dict(zip(st["span_id"], st["stage"]))
    cp, union = _apportion_concurrency(excl, stage_of)

    rows = {}
    for r in st.itertuples():
        row = rows.setdefault(r.stage, {
            "stage": r.stage, "n_spans": 0, "host_inclusive_ns": 0,
            "host_exclusive_ns": 0, "gpu_active_ns": 0, "n_gpu_timed": 0,
            "n_gpu_pending_unresolved": 0,
        })
        row["n_spans"] += 1
        row["host_inclusive_ns"] += r.host_inclusive_ns
        row["host_exclusive_ns"] += iv.total(excl[r.span_id])
        if r.gpu_active_ns is not None and not pd.isna(r.gpu_active_ns):
            row["gpu_active_ns"] += int(r.gpu_active_ns)
            row["n_gpu_timed"] += 1
        elif r.gpu_pending:
            row["n_gpu_pending_unresolved"] += 1

    for stage, row in rows.items():
        row["critical_path_ns"] = int(round(cp.get(stage, 0.0)))
        # 一条 device 时长都没有 → 置 None，而不是留个会被误读成 0 的零
        if row["n_gpu_timed"] == 0:
            row["gpu_active_ns"] = None
        row["gpu_timing_coverage"] = (
            row["n_gpu_timed"] / row["n_spans"] if row["n_spans"] else 0.0
        )
    out = pd.DataFrame(list(rows.values())).sort_values(
        "critical_path_ns", ascending=False).reset_index(drop=True)
    return out, {
        "union_ns": union,
        "n_spans": len(st),
        "sum_host_inclusive_ns": int(st["host_inclusive_ns"].sum()),
        "overlap_factor": (float(st["host_inclusive_ns"].sum()) / union
                           if union else None),
    }
