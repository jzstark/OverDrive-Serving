"""Run manifest（spec §6）。

声明式 YAML。模式是 manifest 字段，**禁止运行中切换**（§5.2）。
"""

import yaml

REQUIRED = ("workload", "variant", "baseline_role", "execution", "stream",
            "arrival", "measurement", "memory")

VARIANTS = (
    "native_code",
    "native_code_author_repaired_release",
    "paper_reconstructed",
    "online_realistic",
)
BASELINE_ROLES = ("fidelity_primary", "system_primary", "secondary")
BACKENDS = ("hf", "vllm", "sglang", "native")
MODES = ("production", "microscope")
MINDDRIVE_EXECUTION_MODES = ("open_loop_replay", "closed_loop_native")

DEFAULTS = {
    "adapter_cfg": {},
    "replay": {"prefetch_capacity": 4, "page_cache_policy": "warm"},
    "warmup": {"frames": 0, "mode": "steady"},
    "randomization": {},
    "gpu": {},
    "seed": 0,
    "repeats": 1,
    "tags": [],
}


def load(path):
    with open(path, encoding="utf-8") as fh:
        m = yaml.safe_load(fh)
    return validate(m)


def validate(m):
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise ValueError("manifest 缺字段：%s" % ", ".join(missing))
    for k, v in DEFAULTS.items():
        m.setdefault(k, v)

    if m["variant"] not in VARIANTS:
        raise ValueError("variant 必须取自 %s" % (VARIANTS,))
    if m["baseline_role"] not in BASELINE_ROLES:
        raise ValueError("baseline_role 必须取自 %s" % (BASELINE_ROLES,))
    if m["execution"].get("backend") not in BACKENDS:
        raise ValueError("execution.backend 必须取自 %s" % (BACKENDS,))
    if m["measurement"].get("mode") not in MODES:
        raise ValueError("measurement.mode 必须取自 %s（且不得运行中切换）" % (MODES,))
    if "deadline_ms" not in m["measurement"]:
        raise ValueError("measurement.deadline_ms 是 per-workload 必填字段（spec §6）")
    # 即使 tiering 关闭也必须显式声明，避免"没写"和"关了"混为一谈
    if "tiering_policy" not in m["memory"]:
        raise ValueError("memory.tiering_policy 必须显式声明（关闭时写 none）")
    if m["workload"] == "safeauto":
        cfg = m["adapter_cfg"]
        if cfg.get("variant") != m["variant"]:
            raise ValueError("SafeAuto adapter_cfg.variant 必须与 manifest variant 完全一致")
        repaired = m["variant"] == "native_code_author_repaired_release"
        expected_mln_enabled = repaired
        expected_mln_status = (
            "available_author_repaired_release"
            if repaired else "unavailable_missing_weights"
        )
        if cfg.get("mln_enabled") is not expected_mln_enabled:
            raise ValueError("SafeAuto mln_enabled 与 variant 的 D30/D38 语义不一致")
        if cfg.get("mln_status") != expected_mln_status:
            raise ValueError("SafeAuto mln_status 与 variant 的 D30/D38 语义不一致")
        if not isinstance(cfg.get("rag_enabled"), bool):
            raise ValueError("SafeAuto rag_enabled 必须显式为 true 或 false")
        if int(cfg.get("rag_topk", 0)) != 2:
            raise ValueError("SafeAuto rag_topk 必须冻结为发布的 2")
    if m["workload"] == "minddrive":
        if m["variant"] != "native_code":
            raise ValueError("MindDrive 只有 D41 的 native_code variant")
        if m.get("execution_mode") not in MINDDRIVE_EXECUTION_MODES:
            raise ValueError("MindDrive execution_mode 必须取自 %s" % (MINDDRIVE_EXECUTION_MODES,))
        if m["execution_mode"] == "open_loop_replay":
            if m["execution"].get("backend") != "native":
                raise ValueError("MindDrive open_loop_replay 必须使用 native backend")
            if m["adapter_cfg"].get("cot_off_status") != "unavailable_no_released_semantically_valid_off_path":
                raise ValueError("MindDrive 必须显式记录 D41 的 native CoT-off unavailable 状态")
    a = m["arrival"]
    if "max_outstanding" not in a:
        raise ValueError("arrival.max_outstanding 必须有限且在对比中保持一致")
    a.setdefault("backpressure", "drop_oldest")
    a.setdefault("cancel_inflight", False)
    return m


def dump(m, path):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(m, fh, allow_unicode=True, sort_keys=False)
