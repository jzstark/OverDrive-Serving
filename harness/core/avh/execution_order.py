"""M6-readiness ②：预生成执行顺序文件（M6_PREREGISTRATION §7）。

**不新造随机化框架**：仅用 `random.Random(20260810)` 对已展开的 run 单元做确定性交错，
产出**完整执行顺序 + 内容 SHA-256**。formal 开始后不得重排；失败项只按原位置恢复。

覆盖范围（D57 后 + 用户裁决「全枚举 + 标状态」）：枚举全部 M6 目标 formal 单元格作 canonical
覆盖台账；**仅当前本地可执行者（开环 production+microscope）分配执行 seq 并交错**，闭环 /
3B 闭环 / B2-B4 入档标 unavailable/deferred + reason 但不占 seq。standup 完成后可按原位置补 seq。

cell 拓扑（execution_mode × backend × scale × status）编码既有 decision 语义为常量；arrival 参数
（fixed_rate_hz、saturate max_outstanding）与 production_repeats 从 run matrix 读，保持单一真相源。
deadline **不是** run 维度（deadline 离线可重算，已由 metrics 证实）。

microscope = representative 子集（§4）：每个 schedulable (workload×execution_mode×backend×scale)
组合取**单个** representative arrival config（fixed_rate 最高档，最饱和、最能暴露 stage 结构），
1 repeat；不乘 arrival 全集，避免大 tensor 在所有 full run 保存。
"""

import hashlib
import json
import random
from collections import OrderedDict

import yaml

RANDOMIZATION_SEED = 20260810
SCHEDULABLE = "schedulable"

# canonical 单元格拓扑：(execution_mode, backend, scale, status, reason)
# backend 仅对 impromptu 是真维度（C1 载体 hf/vllm/sglang）；其余为单值 variant/mode 占位。
CANONICAL_CELLS = {
    "impromptu": [
        ("open_loop_replay", "hf", None, SCHEDULABLE, ""),
        ("open_loop_replay", "vllm", None, SCHEDULABLE, ""),
        ("open_loop_replay", "sglang", None, SCHEDULABLE, ""),
    ],
    "simlingo": [
        # D24/D61 双路径：Plan A replay 是 avh 开环 replay（可 fixed-rate/saturate；F3/F4/F5 非
        # headline 表征；**不产 Plan B absolute-latency headline**）。
        ("open_loop_replay", "plan_a_replay", None, SCHEDULABLE,
         "D24：Plan A code/action fidelity + F3/F4/F5 非 headline；不冒充 Plan B absolute latency"),
        # Plan B/live 是 CARLA evaluator 路径（system/fidelity primary，task-native 20Hz，**不套开环
        # saturate sweep**；进 headline 用 seeds {0,1,2}）；本地 CARLA standup pending。
        ("closed_loop_native", "plan_b_live_native", None, "unavailable_local_pending_standup",
         "D24 Plan B system/fidelity primary，task-native 20Hz，无开环 saturate；CARLA standup pending（D61）"),
    ],
    "safeauto": [
        ("online_realistic", "online_realistic", None, SCHEDULABLE, ""),
    ],
    "minddrive": [
        ("open_loop_replay", "native", "0.5B", SCHEDULABLE, ""),
        ("open_loop_replay", "native", "3B", SCHEDULABLE, ""),   # scale sensitivity, open-loop only
        ("closed_loop_native", "native", "0.5B", "unavailable_local_pending_standup",
         "CARLA service-profile standup pending；D41/D46-D53 仅 golden DS/SR，非 formal service profile"),
        ("closed_loop_native", "native", "3B", "unavailable_local",
         "D55：24GB 4090 CARLA + 3B 同卡 OOM"),
    ],
}
WORKLOADS = ("impromptu", "simlingo", "safeauto", "minddrive")


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _scale_tag(scale):
    return scale.replace(".", "p") if scale else "na"


def _arrival_configs(wl_matrix):
    """从 run matrix 的 workload arrival 展开 production arrival config 列表（保持顺序）。"""
    arrival = wl_matrix["arrival"]
    configs = []
    for hz in arrival["fixed_rate_hz"]:
        configs.append({"policy": "fixed_rate", "playback_hz": hz, "max_outstanding": 1,
                        "tag": "fr%s" % hz})
    sat = arrival["saturate"]
    for mo in sat["max_outstanding"]:
        configs.append({"policy": "saturate", "max_outstanding": mo,
                        "backpressure": sat.get("backpressure", "drop_oldest"),
                        "cancel_inflight": sat.get("cancel_inflight", False),
                        "tag": "sat%s" % mo})
    return configs


def _microscope_config(wl_matrix):
    """representative microscope config：fixed_rate 最高档单点。"""
    hz = max(wl_matrix["arrival"]["fixed_rate_hz"])
    return {"policy": "fixed_rate", "playback_hz": hz, "max_outstanding": 1, "tag": "fr%s" % hz}


def _cell_id(wl, mode, backend, scale):
    return "%s.%s.%s.%s" % (wl, mode, backend, _scale_tag(scale))


def _run_record(wl, mode, backend, scale, arrival, run_mode, repeat):
    cell = _cell_id(wl, mode, backend, scale)
    run_id = "%s.%s.%s%s" % (cell, arrival["tag"], run_mode[:4],
                             "" if run_mode == "microscope" else ".r%d" % repeat)
    rec = OrderedDict([
        ("run_id", run_id), ("cell_id", cell), ("workload", wl),
        ("execution_mode", mode), ("backend", backend), ("scale", scale),
        ("arrival", arrival), ("mode", run_mode), ("repeat_index", repeat),
    ])
    return rec


def _config_key(r):
    return (r["cell_id"], r["arrival"]["tag"])


def _interleave(runs, seed):
    """两层交错，满足 §7「按 workload 交错、同 config repeat 分散」：

    1. **workload 内**：把该 workload 的 config（seed 打散顺序）做逐轮 round-robin，第 r 轮把
       config 顺序旋转 r 位 —— 每 config 一轮出一个 repeat，故同 config 的多 repeat 被其余
       config 隔开，绝不相邻（config 数 ≥6，旋转保证轮边界也不同 config）。
    2. **workload 间**：对各 workload 的子序列做 round-robin，尽量让相邻 run 属不同 workload；
       末尾最长 workload 单独收尾时，其子序列本身已满足同 config 不相邻。

    scene-block 交错在 run（整流）粒度不适用——scene 顺序由 stream 决定，不在本文件范围（见 notes）。
    """
    rng = random.Random(seed)
    by_wl = OrderedDict((wl, OrderedDict()) for wl in WORKLOADS)
    for r in runs:
        by_wl.setdefault(r["workload"], OrderedDict()).setdefault(_config_key(r), []).append(r)

    per_wl = []
    for cfgs in by_wl.values():
        if not cfgs:
            continue
        keys = list(cfgs.keys())
        rng.shuffle(keys)
        k = len(keys)
        max_rep = max(len(v) for v in cfgs.values())
        seq = []
        for rep in range(max_rep):
            rotated = keys[rep % k:] + keys[:rep % k]
            for ck in rotated:
                if rep < len(cfgs[ck]):
                    seq.append(cfgs[ck][rep])
        per_wl.append(seq)

    result, idxs = [], [0] * len(per_wl)
    remaining = sum(len(s) for s in per_wl)
    while remaining:
        for qi, s in enumerate(per_wl):
            if idxs[qi] < len(s):
                result.append(s[idxs[qi]])
                idxs[qi] += 1
                remaining -= 1
    return result


def build_order(matrix, seed=RANDOMIZATION_SEED, run_matrix_meta=None):
    """从 run matrix 生成执行顺序 payload（含 content_sha256）。"""
    if matrix.get("randomization_seed") != seed:
        raise ValueError("run matrix randomization_seed(%s) 与请求 seed(%s) 不一致"
                         % (matrix.get("randomization_seed"), seed))
    repeats = matrix["statistics"]["production_repeats"]
    wls = matrix["workloads"]

    cells, prod_runs, micro_runs = [], [], []
    for wl in WORKLOADS:
        wl_matrix = wls[wl]
        for mode, backend, scale, status, reason in CANONICAL_CELLS[wl]:
            cells.append(OrderedDict([
                ("cell_id", _cell_id(wl, mode, backend, scale)),
                ("workload", wl), ("execution_mode", mode), ("backend", backend),
                ("scale", scale), ("status", status), ("reason", reason),
            ]))
            if status != SCHEDULABLE:
                continue
            for arrival in _arrival_configs(wl_matrix):
                for r in range(repeats):
                    prod_runs.append(_run_record(wl, mode, backend, scale, arrival,
                                                 "production", r))
            micro_runs.append(_run_record(wl, mode, backend, scale,
                                           _microscope_config(wl_matrix), "microscope", 0))

    prod_order = _interleave(prod_runs, seed)
    micro_order = _interleave(micro_runs, seed + 1)   # 独立段，独立子 seed
    for seq, rec in enumerate(prod_order):
        rec["seq"] = seq
        rec.move_to_end("seq", last=False)
    for seq, rec in enumerate(micro_order):
        rec["seq"] = seq
        rec.move_to_end("seq", last=False)

    body = {
        "schema": "m6_execution_order_v2",
        "supersedes": "m6_execution_order_v1 (pre-D61; SimLingo cell corrected to two-path per D61/D24; "
                      "145-run sequence unchanged; old version preserved in git history)",
        "randomization_seed": seed,
        "generated_from": run_matrix_meta or {},
        "interleave": "workload_round_robin_seeded",
        "notes": ("run 粒度交错按 workload round-robin；deadline 非 run 维度（离线重算）；"
                  "scene-block 交错在整流 run 粒度不适用，scene 顺序由 stream 决定。"),
        "cells": [dict(c) for c in cells],
        "production_order": [dict(r) for r in prod_order],
        "microscope_order": [dict(r) for r in micro_order],
    }
    body["content_sha256"] = _sha256_bytes(_canonical_json({
        k: body[k] for k in ("randomization_seed", "cells", "production_order", "microscope_order")
    }).encode("utf-8"))
    return body


def content_sha256(body):
    """重算 content 指纹（不含 content_sha256 字段本身）。"""
    return _sha256_bytes(_canonical_json({
        k: body[k] for k in ("randomization_seed", "cells", "production_order", "microscope_order")
    }).encode("utf-8"))


def verify_order(body):
    """校验 content_sha256 自洽；返回问题列表（空 = 通过）。"""
    errors = []
    if body.get("schema") not in ("m6_execution_order_v1", "m6_execution_order_v2"):
        errors.append("schema 必须为 m6_execution_order_v1/v2")
    if body.get("randomization_seed") != RANDOMIZATION_SEED:
        errors.append("randomization_seed 必须为 %d" % RANDOMIZATION_SEED)
    stored = body.get("content_sha256")
    if not stored:
        errors.append("缺 content_sha256")
    elif stored != content_sha256(body):
        errors.append("content_sha256 与内容不一致（文件被改动或未按 seed 重排）")
    # schedulable 才有 seq；seq 连续
    for name in ("production_order", "microscope_order"):
        seqs = [r.get("seq") for r in body.get(name, [])]
        if seqs != list(range(len(seqs))):
            errors.append("%s 的 seq 必须从 0 连续递增" % name)
    return errors


def write_order(path, body):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(body, fh, allow_unicode=True, sort_keys=False)


def load_order(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
