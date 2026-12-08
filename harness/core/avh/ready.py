"""``avh ready``：M6-formal 解锁前的 fail-closed 就绪检查（M6_PREREGISTRATION §9.8）。

七类检查，全部通过才 PASS。**fail-closed**：任何工件缺失、未冻结、或 hash 不符一律 FAIL，
绝不 skip / warn / 降级。它只**核验**冻结语义，不放宽也不代填——所报 PASS 是 M6-formal
解锁的必要条件之一（另需 §9 全工件 SHA 冻结）。

输入 = 一份 readiness lock（`m6_readiness_lock_v1`），枚举 §9 各工件的路径 + 冻结 SHA-256。
lock 缺失即视为「未冻结」→ 四类以 lock 为据的检查全 FAIL（当前 readiness 阶段的正常状态）。

七类（STATUS 指针的「7 类检查」）：
  1. registry/deadline/tap/alignment  —— 对照 §2/§4/§5/§7b 冻结常量核验 run matrix 语义
  2. stream/split/data-use hash        —— split ledger 冻结 + 四 split 不重叠 + 数据用途台账 + 流内容 hash
  3. run matrix hash                    —— run matrix 文件 SHA 冻结 + frozen:true + seed
  4. order 文件 + hash                  —— 执行顺序文件冻结 + seed 20260810
  5. repeats/bootstrap 协议            —— 对照 §7 冻结统计常量
  6. golden/evaluator/observability     —— 每 workload 显式声明（available 或 unavailable_* token）
  7. GPU lock / 磁盘 / 环境 provenance  —— 锁机制 + 磁盘余量 + 干净 git 的环境快照
"""

import hashlib
from collections import namedtuple
import os
from pathlib import Path

import yaml

from . import stream as stream_mod

# ---- 冻结常量（M6_PREREGISTRATION frozen v1 的机器编码；prereg 是真相源）----

RANDOMIZATION_SEED = 20260810

# §2 deadline（{ms, source}）
FROZEN_DEADLINE = {
    "impromptu": {"ms": 250, "source": "experimental"},
    "simlingo": {"ms": 50, "source": "task_native"},
    "safeauto": {"ms": 500, "source": "experimental"},
    "minddrive": {"ms": 50, "source": "task_native"},
}

# §4 tap 分层（全局）
FROZEN_TAP = {
    "full_production": ["L0", "L1"],
    "microscope_subset": ["L0", "L1", "L2", "nsight"],
}

# §7 统计协议（全局）
FROZEN_STATS = {
    "production_repeats": 3,
    "microscope_repeats": 1,
    "closed_loop_headline_seeds": [0, 1, 2],
    "bootstrap": {
        "kind": "hierarchical", "iterations": 10000, "seed": RANDOMIZATION_SEED,
        "level1": "scene_or_route", "level2": "nested_run",
        "ci": "percentile_95", "p99": "scene_block",
    },
}

# §5/§7b：F3 与 F5 载体。非载体 workload 必须在 excluded_findings 显式排除。
FROZEN_F3_CARRIERS = {"impromptu", "simlingo"}
FROZEN_F5_CARRIERS = {"impromptu", "simlingo"}

# D58/D59：正式 run 的 split/用途/claim 绑定，须在 run matrix 显式声明并与 ledger 交叉核验。
# MindDrive/SafeAuto 绑 dev（descriptive_only）；Impromptu/SimLingo production 绑最终 test。
FROZEN_BINDING = {
    "safeauto": {"data_split": "dev", "data_use": "preexisting_observed_exploratory",
                 "claim_scope": "descriptive_only_D35"},
    "minddrive": {"data_split": "dev", "data_use": "preexisting_observed_exploratory",
                  "claim_scope": "descriptive_only"},
    "impromptu": {"data_split": "test", "data_use": "prospective_unseen_test"},
    "simlingo": {"data_split": "test", "data_use": "prospective_unseen_test"},
}

# §6 数据用途三级
DATA_USE_TIERS = {
    "prospective_unseen_test",
    "prior_preregistered_evidence",
    "preexisting_observed_exploratory",
}
SPLIT_NAMES = ("adapter_golden", "calibration", "dev", "test")

WORKLOADS = ("impromptu", "simlingo", "safeauto", "minddrive")

# D3：项目在 4090 机的硬存储预算（非物理分区容量）。
FROZEN_DISK_BUDGET_GB = 659
# 冻结真相源：prereg 本身必须入 lock 并核验 SHA，否则冻结后改 prereg 仍可 7/7 PASS。
PREREG_PATH = "M6_PREREGISTRATION.md"
# cat-6：unavailable 精确白名单（fail-closed，不接受任意/拼错 unavailable_*）。
CAT6_UNAVAILABLE_ALLOWLIST = {
    ("safeauto", "evaluator"): {"token": "unavailable_no_vendored_coco_caption_D33",
                                "required_decisions": {"D33"}},
}
# cat-6：某些 available 状态须携机器可读附加字段（如 MindDrive observability F4-partial）。
CAT6_AVAILABLE_REQUIRED = {
    ("minddrive", "observability"): {"coverage": "partial",
                                     "required_present": ("available_taps", "unavailable_taps", "decision")},
}

# D62：campaign-era 证据（lock v2 全局 campaign_readiness），cat-7 机械验证。
CAMPAIGN_READINESS_KEYS = ("preflight", "shadow_smoke", "disk_peak", "timeout_policy",
                           "protocol_failure_quarantine", "supervisor_regression")
EXPECTED_MINDDRIVE_IMAGE_ID = "sha256:6c866ab6ea02c98f554c000ae03eed524a4e0ed242e1fe5197eedc92b098dce6"
EXPECTED_RUNTIMES = {"impromptu_hf", "impromptu_vllm", "impromptu_sglang",
                     "simlingo", "safeauto", "minddrive_container"}
EXPECTED_SHADOW_CELLS = 6
FINAL_DISK_GATE = "campaign_peak_headroom_v1"

CATEGORIES = (
    "registry_deadline_tap_alignment",
    "stream_split_datause_hash",
    "run_matrix_hash",
    "order_file_hash",
    "repeats_bootstrap_protocol",
    "golden_evaluator_observability",
    "gpu_disk_env_provenance",
)

Check = namedtuple("Check", "category name ok detail")


def _ok(category, name, detail=""):
    return Check(category, name, True, detail)


def _fail(category, name, detail):
    return Check(category, name, False, detail)


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _resolve(repo_root, path):
    p = Path(path)
    return p if p.is_absolute() else Path(repo_root) / p


# ---- 类别 1：registry / deadline / tap / alignment ----

def _check_registry(matrix, workload):
    cat = "registry_deadline_tap_alignment"
    out = []
    wls = (matrix or {}).get("workloads") or {}
    entry = wls.get(workload)
    if entry is None:
        return [_fail(cat, "workload_present", "run matrix 无 workload %r" % workload)]

    want = FROZEN_DEADLINE[workload]
    if entry.get("d_primary_ms") != want["ms"]:
        out.append(_fail(cat, "d_primary_ms",
                         "%s != 冻结 %sms" % (entry.get("d_primary_ms"), want["ms"])))
    else:
        out.append(_ok(cat, "d_primary_ms", "%sms" % want["ms"]))
    if entry.get("d_primary_source") != want["source"]:
        out.append(_fail(cat, "d_primary_source",
                         "%s != 冻结 %s" % (entry.get("d_primary_source"), want["source"])))
    else:
        out.append(_ok(cat, "d_primary_source", want["source"]))

    if not entry.get("fidelity_reference"):
        out.append(_fail(cat, "fidelity_reference", "缺 fidelity_reference（§1 registry）"))
    else:
        out.append(_ok(cat, "fidelity_reference"))
    modes = entry.get("execution_modes")
    if not modes or not all(isinstance(m, str) for m in modes):
        out.append(_fail(cat, "execution_modes", "execution_modes 必须为非空字符串列表"))
    else:
        out.append(_ok(cat, "execution_modes", ",".join(modes)))

    # tap 分层（全局，逐次核验）
    if (matrix.get("tap_tiers") or {}) != FROZEN_TAP:
        out.append(_fail(cat, "tap_tiers", "tap_tiers 不等于 §4 冻结值 %s" % FROZEN_TAP))
    else:
        out.append(_ok(cat, "tap_tiers"))

    # alignment：F3/F5 载体一致性
    findings = set(entry.get("findings") or [])
    excluded = set(entry.get("excluded_findings") or [])
    for tag, carriers in (("F3", FROZEN_F3_CARRIERS), ("F5", FROZEN_F5_CARRIERS)):
        # findings 用了 F1_weak / F4_partial 等后缀，这里只看 F3/F5 精确标签
        is_carrier = workload in carriers
        present = tag in findings
        excl = tag in excluded
        if is_carrier and not present:
            out.append(_fail(cat, "alignment_%s" % tag, "%s 载体缺 findings.%s" % (workload, tag)))
        elif not is_carrier and not excl:
            out.append(_fail(cat, "alignment_%s" % tag,
                             "%s 非 %s 载体，须在 excluded_findings 显式排除" % (workload, tag)))
        else:
            out.append(_ok(cat, "alignment_%s" % tag))
    return out


# ---- 类别 5：repeats / bootstrap 协议 ----

def _check_statistics(matrix):
    cat = "repeats_bootstrap_protocol"
    stats = (matrix or {}).get("statistics")
    if stats != FROZEN_STATS:
        return [_fail(cat, "statistics", "statistics 不等于 §7 冻结协议")]
    return [_ok(cat, "statistics")]


# ---- 类别 3：run matrix hash ----

def _check_run_matrix_hash(repo_root, lock, matrix):
    cat = "run_matrix_hash"
    out = []
    decl = (lock or {}).get("run_matrix")
    if not decl or "path" not in decl or "sha256" not in decl:
        return [_fail(cat, "declared", "lock 未声明 run_matrix.{path,sha256}")]
    path = _resolve(repo_root, decl["path"])
    if not path.is_file():
        return [_fail(cat, "present", "run matrix 文件不存在: %s" % path)]
    actual = _sha256_file(path)
    if actual != decl["sha256"]:
        out.append(_fail(cat, "sha256", "run matrix hash 不符 (冻结=%s...)" % decl["sha256"][:12]))
    else:
        out.append(_ok(cat, "sha256"))
    if (matrix or {}).get("frozen") is not True:
        out.append(_fail(cat, "frozen_flag", "run matrix frozen 必须为 true"))
    else:
        out.append(_ok(cat, "frozen_flag"))
    if (matrix or {}).get("randomization_seed") != RANDOMIZATION_SEED:
        out.append(_fail(cat, "seed", "randomization_seed 必须为 %d" % RANDOMIZATION_SEED))
    else:
        out.append(_ok(cat, "seed"))

    # 冻结真相源：prereg 必须入 lock 并核验 SHA（否则冻结后改 prereg 仍可 7/7 PASS）。
    pre = (lock or {}).get("preregistration")
    if not pre or "path" not in pre or "sha256" not in pre:
        out.append(_fail(cat, "preregistration", "lock 未声明 preregistration.{path,sha256}"))
    else:
        ppath = _resolve(repo_root, pre["path"])
        if not ppath.is_file():
            out.append(_fail(cat, "preregistration", "prereg 文件不存在: %s" % pre["path"]))
        elif _sha256_file(ppath) != pre["sha256"]:
            out.append(_fail(cat, "preregistration", "prereg SHA 不符（冻结后被改）"))
        else:
            out.append(_ok(cat, "preregistration"))
    return out


# ---- 类别 4：order 文件 + hash ----

def _check_order_file(repo_root, lock):
    cat = "order_file_hash"
    decl = (lock or {}).get("order_file")
    if not decl or "path" not in decl or "sha256" not in decl:
        return [_fail(cat, "declared", "lock 未声明 order_file.{path,sha256}")]
    path = _resolve(repo_root, decl["path"])
    if not path.is_file():
        return [_fail(cat, "present", "执行顺序文件不存在: %s" % path)]
    out = []
    if _sha256_file(path) != decl["sha256"]:
        out.append(_fail(cat, "sha256", "order 文件 hash 不符"))
    else:
        out.append(_ok(cat, "sha256"))
    try:
        content = _load_yaml(path)
    except (OSError, yaml.YAMLError) as e:
        return out + [_fail(cat, "parse", "order 文件不可解析: %s" % e)]
    if (content or {}).get("randomization_seed") != RANDOMIZATION_SEED:
        out.append(_fail(cat, "seed", "order 文件 seed 必须为 %d" % RANDOMIZATION_SEED))
    else:
        out.append(_ok(cat, "seed"))
    return out


# ---- 类别 2：stream / split / data-use hash ----

def _check_binding(cat, matrix, ledger, workload):
    """D58/D59：run matrix 的 data_split/data_use/claim_scope 须与冻结绑定一致，且与 ledger
    交叉核验（绑定的 split 已 resolved；ledger 的 bound_split 与 run matrix 相符）。"""
    out = []
    want = FROZEN_BINDING[workload]
    entry = ((matrix or {}).get("workloads") or {}).get(workload) or {}
    for key, val in want.items():
        if entry.get(key) != val:
            out.append(_fail(cat, "binding.%s" % key,
                             "run matrix %s.%s=%r != 冻结 %r" % (workload, key, entry.get(key), val)))
    if out:
        return out  # run matrix 绑定不符时不再深入 ledger 交叉核验
    # 绑定的 split 必须在 ledger 里 resolved（available）
    splits = (ledger or {}).get("splits") or {}
    bound = splits.get(want["data_split"]) or {}
    if bound.get("status") != "available":
        out.append(_fail(cat, "binding.resolved",
                         "绑定 split '%s' 在 ledger 非 available（=%s）" % (want["data_split"], bound.get("status"))))
    # ledger 里任何带 bound_split 的 split（如 MindDrive test）必须与 run matrix data_split 相符
    for name, s in splits.items():
        if s.get("bound_split") and s["bound_split"] != want["data_split"]:
            out.append(_fail(cat, "binding.bound_split",
                             "ledger %s.bound_split=%s != run matrix data_split=%s"
                             % (name, s["bound_split"], want["data_split"])))
    if not out:
        out.append(_ok(cat, "binding", "%s→%s" % (workload, want["data_split"])))
    return out


def _check_split(repo_root, lock, workload, matrix=None):
    cat = "stream_split_datause_hash"
    wl = ((lock or {}).get("workloads") or {}).get(workload) or {}
    decl = wl.get("split_ledger")
    if not decl or "path" not in decl or "sha256" not in decl:
        return [_fail(cat, "declared", "lock 未声明 %s.split_ledger.{path,sha256}" % workload)]
    path = _resolve(repo_root, decl["path"])
    if not path.is_file():
        return [_fail(cat, "present", "split ledger 不存在: %s" % path)]
    out = []
    if _sha256_file(path) != decl["sha256"]:
        out.append(_fail(cat, "ledger_sha256", "split ledger hash 不符"))
    else:
        out.append(_ok(cat, "ledger_sha256"))
    try:
        ledger = _load_yaml(path)
    except (OSError, yaml.YAMLError) as e:
        return out + [_fail(cat, "parse", "split ledger 不可解析: %s" % e)]

    # split 语义（present / 非重叠 / 三级 tier / 特殊状态白名单 / observation_audit / **pending 一律
    # FAIL**）委托给 data_ledger.verify_ledger（require_resolved=True），保证 M6-formal gate 与
    # `avh data verify` 用同一实现，且 gate 不放行任何未 resolved 的 split。
    from . import data_ledger as dl

    sem_errors = dl.verify_ledger(ledger or {}, repo_root=repo_root, require_resolved=True)
    if sem_errors:
        for e in sem_errors:
            out.append(_fail(cat, "semantics", e))
    else:
        out.append(_ok(cat, "semantics"))

    # 流内容 hash：每条声明的流，重算内容 hash 对齐台账（防篡改）；缺失/exists=False 一律 FAIL。
    streams = (ledger or {}).get("streams") or []
    for st in streams:
        name = st.get("name", "?")
        sdir = Path(os.path.expanduser(st.get("resolved") or st.get("dir", "")))
        if not sdir.is_absolute():
            sdir = Path(repo_root) / sdir
        if not (sdir / "stream.yaml").is_file():
            out.append(_fail(cat, "stream[%s]" % name, "stream 目录缺失: %s" % sdir))
            continue
        try:
            frames = stream_mod.load_file_stream(sdir)["frames"]
        except Exception as e:  # noqa: BLE001 - 任何解析失败都 fail-closed
            out.append(_fail(cat, "stream[%s]" % name, "无法读取 stream: %s" % e))
            continue
        if stream_mod.stream_hash(frames) != st.get("sha256"):
            out.append(_fail(cat, "stream[%s]" % name, "stream 内容 hash 不符"))
        else:
            out.append(_ok(cat, "stream[%s]" % name))
    if not streams:
        out.append(_fail(cat, "streams_declared", "split ledger 未声明任何已存在 stream"))

    # D58/D59：run matrix split/data-use/claim 绑定与 ledger 交叉核验
    out += _check_binding(cat, matrix, ledger, workload)
    return out


# ---- 类别 6：golden / evaluator / observability ----

def _check_one_status(cat, repo_root, workload, key, block):
    """available → 必须绑定实际存在且 SHA 冻结的 evidence（+ 必需附加字段）；
    unavailable/not_applicable → 只允许精确白名单 token + 必需 decision 引用（fail-closed）。"""
    if not isinstance(block, dict):
        return _fail(cat, key, "%s 须为 dict" % key)
    status = block.get("status")
    if status == "available":
        ev = block.get("evidence")
        if not isinstance(ev, dict) or "path" not in ev or "sha256" not in ev:
            return _fail(cat, key, "%s available 须绑定 evidence{path,sha256}（不得仅文本 ref 自证）" % key)
        p = _resolve(repo_root, ev["path"])
        if not p.is_file():
            return _fail(cat, key, "%s evidence 文件不存在: %s" % (key, ev["path"]))
        if _sha256_file(p) != ev["sha256"]:
            return _fail(cat, key, "%s evidence SHA 不符（冻结后被改）" % key)
        req = CAT6_AVAILABLE_REQUIRED.get((workload, key))
        if req:
            if block.get("coverage") != req["coverage"]:
                return _fail(cat, key, "%s 须 coverage=%s（机器可读）" % (key, req["coverage"]))
            missing = [f for f in req["required_present"] if not block.get(f)]
            if missing:
                return _fail(cat, key, "%s 缺机器可读字段: %s" % (key, ", ".join(missing)))
        return _ok(cat, key, "available")
    allowed = CAT6_UNAVAILABLE_ALLOWLIST.get((workload, key))
    if allowed is None:
        return _fail(cat, key, "%s/%s 不在 unavailable 白名单，禁止 %r（fail-closed）"
                     % (workload, key, status))
    if status != allowed["token"]:
        return _fail(cat, key, "%s token 必须精确为 %s（不接受任意/拼错 unavailable_*）"
                     % (key, allowed["token"]))
    if not allowed["required_decisions"] <= set(block.get("decision") or []):
        return _fail(cat, key, "%s 必须引用 decision %s" % (key, sorted(allowed["required_decisions"])))
    return _ok(cat, key, status)


def _check_golden_eval_obs(repo_root, lock, workload):
    cat = "golden_evaluator_observability"
    wl = ((lock or {}).get("workloads") or {}).get(workload) or {}
    return [_check_one_status(cat, repo_root, workload, key, wl.get(key))
            for key in ("golden", "evaluator", "observability")]


# ---- 类别 7：GPU lock / 磁盘 / 环境 provenance ----

def _check_gpu_disk_env(repo_root, lock, workload):
    cat = "gpu_disk_env_provenance"
    wl = ((lock or {}).get("workloads") or {}).get(workload) or {}
    out = []

    gpu = wl.get("gpu_lock") or {}
    if not gpu.get("mechanism") or not gpu.get("device_ids"):
        out.append(_fail(cat, "gpu_lock", "gpu_lock 须声明 mechanism + device_ids"))
    else:
        out.append(_ok(cat, "gpu_lock", gpu["mechanism"]))

    disk = wl.get("disk") or {}
    headroom = disk.get("headroom_gb")
    if disk.get("budget_gb") != FROZEN_DISK_BUDGET_GB:
        out.append(_fail(cat, "disk", "disk.budget_gb 须为 D3 冻结的 %dGB（当前=%r；勿写物理分区容量）"
                         % (FROZEN_DISK_BUDGET_GB, disk.get("budget_gb"))))
    elif disk.get("decision") != "D3":
        out.append(_fail(cat, "disk", "disk.decision 须为 D3"))
    elif not isinstance(headroom, (int, float)) or headroom <= 0:
        out.append(_fail(cat, "disk", "disk.headroom_gb 须为正数"))
    else:
        out.append(_ok(cat, "disk", "budget=%dGB 余量=%sGB" % (FROZEN_DISK_BUDGET_GB, headroom)))

    out.append(_check_env_provenance(cat, repo_root, wl.get("env_provenance") or {}))
    out += _check_campaign_readiness(cat, repo_root, lock)   # D62：campaign-era 证据
    return out


def _check_env_provenance(cat, repo_root, env):
    path = env.get("path")
    if not path or "sha256" not in env:
        return _fail(cat, "env_provenance", "缺 env_provenance.{path,sha256}")
    epath = _resolve(repo_root, path)
    if not epath.is_file():
        return _fail(cat, "env_provenance", "env 快照不存在: %s" % epath)
    if _sha256_file(epath) != env["sha256"]:
        return _fail(cat, "env_provenance", "env 快照 hash 不符")
    try:
        import json
        snap = json.loads(epath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return _fail(cat, "env_provenance", "env 快照不可解析: %s" % e)
    if snap.get("git_dirty") is not False:
        return _fail(cat, "env_provenance", "env 快照 git_dirty 必须为 false（工作树须干净）")
    if not snap.get("git_sha") or not snap.get("nvidia_smi"):
        return _fail(cat, "env_provenance", "env 快照缺 git_sha / nvidia_smi")
    return _ok(cat, "env_provenance")


def _load_json(path):
    import json
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _check_campaign_readiness(cat, repo_root, lock):
    """D62：验证全局 campaign_readiness（preflight/shadow/disk）文件+SHA + 内容语义。"""
    cr = (lock or {}).get("campaign_readiness")
    if not cr:
        return [_fail(cat, "campaign_readiness", "lock 缺 campaign_readiness（须 lock v2；不接受 §9-only）")]
    out, docs = [], {}
    for key in CAMPAIGN_READINESS_KEYS:
        decl = cr.get(key)
        if not isinstance(decl, dict) or "path" not in decl or "sha256" not in decl:
            out.append(_fail(cat, "cr.%s" % key, "缺 campaign_readiness.%s.{path,sha256}" % key))
            continue
        p = _resolve(repo_root, decl["path"])
        if not p.is_file():
            out.append(_fail(cat, "cr.%s" % key, "%s 文件不存在: %s" % (key, decl["path"])))
        elif _sha256_file(p) != decl["sha256"]:
            out.append(_fail(cat, "cr.%s" % key, "%s SHA 漂移" % key))
        else:
            try:
                docs[key] = _load_yaml(p)  # JSON is valid YAML; quarantine ledger is YAML.
                out.append(_ok(cat, "cr.%s" % key))
            except (OSError, ValueError) as e:
                out.append(_fail(cat, "cr.%s" % key, "%s 不可解析: %s" % (key, e)))

    # preflight：GPU locked + 6 runtime available + MindDrive image/labels 正确
    pf = docs.get("preflight")
    if pf is not None:
        errs = []
        if not (pf.get("gpu") or {}).get("locked"):
            errs.append("GPU 未锁")
        rts = pf.get("runtimes") or {}
        if set(rts) != EXPECTED_RUNTIMES or not all(r.get("available") for r in rts.values()):
            errs.append("6 runtime 未全 available")
        md = rts.get("minddrive_container") or {}
        if md.get("container_image_id") != EXPECTED_MINDDRIVE_IMAGE_ID or not md.get("labels_verified"):
            errs.append("MindDrive image ID/labels 不符")
        # D73：冻结 preflight 的 run+finalize 闭包必须全 runtime 通过（否则 run/finalize 会缺 pyarrow/pandas 硬失败）
        closures = pf.get("closures") or {}
        if set(closures) != EXPECTED_RUNTIMES or not all(c.get("ok") for c in closures.values()):
            errs.append("runtime closure 未全通过（缺 pyarrow/pandas 等 run+finalize 依赖）")
        out.append(_fail(cat, "cr.preflight_semantics", "; ".join(errs)) if errs
                   else _ok(cat, "cr.preflight_semantics"))

    # shadow：恰 6 冻结 cell、全过、护栏、逐 cell durable 证据 path+sha
    sh = docs.get("shadow_smoke")
    if sh is not None:
        errs = []
        cells = sh.get("cells") or []
        if sh.get("n_cells") != EXPECTED_SHADOW_CELLS or len(cells) != EXPECTED_SHADOW_CELLS:
            errs.append("非恰好 6 cell")
        if not sh.get("all_cells_pass"):
            errs.append("非全通过")
        g = sh.get("guardrails") or {}
        if g.get("prospective_test_consumed") is not False:
            errs.append("prospective_test_consumed 非 false")
        for gk in ("observed_only", "safeauto_cache_only", "fresh_process_per_backend",
                   "minddrive_fresh_pinned_container", "gpu_lock_held_2400"):
            if g.get(gk) is not True:
                errs.append("护栏 %s 非 true" % gk)
        for c in cells:   # 逐 cell durable summary 证据（非仅顶层 JSON）
            dp = c.get("durable_summary_path")
            if not dp or "durable_summary_sha256" not in c:
                errs.append("cell %s 缺 durable summary" % c.get("run_id"))
                continue
            f = _resolve(repo_root, dp)
            if not f.is_file() or _sha256_file(f) != c["durable_summary_sha256"]:
                errs.append("cell %s durable summary 缺失/SHA 漂移" % c.get("run_id"))
        out.append(_fail(cat, "cr.shadow_semantics", "; ".join(errs[:4])) if errs
                   else _ok(cat, "cr.shadow_semantics"))

    # disk：只接受 campaign_peak_headroom_v1 + 实时 free ≥ peak+margin
    dp = docs.get("disk_peak")
    if dp is not None:
        import shutil
        errs = []
        if dp.get("gate") != FINAL_DISK_GATE:
            errs.append("非 %s（拒 preliminary）" % FINAL_DISK_GATE)
        if not dp.get("ok"):
            errs.append("估算 gate 不 ok")
        need = (dp.get("estimated_campaign_peak_gb") or 0) + (dp.get("safety_margin_gb") or 0)
        live_free = round(shutil.disk_usage(repo_root).free / 1e9)
        if live_free < need:
            errs.append("实时 free %dGB < peak+margin %sGB" % (live_free, need))
        out.append(_fail(cat, "cr.disk_final_gate", "; ".join(errs)) if errs
                   else _ok(cat, "cr.disk_final_gate", "live_free=%dGB" % live_free))

    # D66：每个 runtime/scale 都须由可复算的 observed summary 支撑；实际 n_frames 的 wall
    # backstop 由 launcher.load_timeout_policy 在 materialization/execution 时重算。
    tp = docs.get("timeout_policy")
    if tp is not None:
        expected = {"impromptu_hf", "impromptu_vllm", "impromptu_sglang", "simlingo",
                    "safeauto", "minddrive_container:0.5B", "minddrive_container:3B"}
        specs, errs = tp.get("policies") or {}, []
        if tp.get("schema") != "m6_timeout_policy_v2" or set(specs) != expected:  # D74：arrival-aware v2
            errs.append("timeout policy schema/key set 不符")
        for key, spec in specs.items():
            try:
                sp = _resolve(repo_root, spec["observed_summary_path"])
                if not sp.is_file() or _sha256_file(sp) != spec["observed_summary_sha256"]:
                    raise ValueError("observed summary 缺失/SHA 漂移")
                sm = _load_yaml(sp)
                n = sm["counts"]["outputs"] - sm["warmup_frames"]
                actual = sm["t_measure_ns"] / 1e9 / n
                if n <= 0 or abs(actual - spec["observed_seconds_per_frame"]) > 1e-9:
                    raise ValueError("observed seconds/frame 不符")
                if min(spec["safety_multiplier"], spec["setup_safety_multiplier"]) < 1.5:
                    raise ValueError("safety multiplier <1.5")
                if min(spec["setup_minimum_s"], spec["stall_timeout_s"]) <= 0:
                    raise ValueError("setup/stall 非正")
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
                errs.append("%s: %s" % (key, e))
        out.append(_fail(cat, "cr.timeout_policy_semantics", "; ".join(errs[:3])) if errs
                   else _ok(cat, "cr.timeout_policy_semantics"))

    q = docs.get("protocol_failure_quarantine")
    if q is not None:
        errs = []
        if q.get("schema") == "m6_protocol_failure_quarantine_v1":
            entries = [q]
        elif q.get("schema") == "m6_protocol_failure_quarantine_v2":
            entries = q.get("entries") or []
            # 已知封存集合（每新增一次协议失败 quarantine 在此登记）；缺失或含未登记 decision 均 fail-closed
            if {e.get("decision") for e in entries} != {"D66", "D67", "D68", "D74", "D76", "D81"}:
                errs.append("quarantine decision set 不符")
            d81 = [e for e in entries if e.get("decision") == "D81"]
            if (len(d81) != 3 or {e.get("attempt") for e in d81} != {1, 2, 3}
                    or {e.get("campaign_seq") for e in d81} != {142}):
                errs.append("D81 quarantine 须严格包含 seq142 attempts {1,2,3}")
        else:
            entries = []
            errs.append("quarantine schema 不符")
        for entry in entries:
            if entry.get("status") != "PROTOCOL_FAILURE_QUARANTINE" or not isinstance(entry.get("campaign_seq"), int):
                errs.append("quarantine status/seq 不符")
            if not entry.get("regular_file_content_listing_sha256"):
                errs.append("quarantine 缺 integrity hash")
        if not q.get("access_boundary"):
            errs.append("quarantine 缺 access boundary")
        out.append(_fail(cat, "cr.protocol_failure_quarantine", "; ".join(errs)) if errs
                   else _ok(cat, "cr.protocol_failure_quarantine"))

    # D67: the formal supervisor races must be evidenced on the observed-only HF sat2
    # path before any subsequent re-freeze can unlock production.
    sr = docs.get("supervisor_regression")
    if sr is not None:
        errs = []
        summary = sr.get("run_summary") or {}
        if sr.get("schema") != "m6_d67_observed_hf_sat2_evidence_v1":
            errs.append("supervisor regression schema 不符")
        if sr.get("stream") != "impromptu/mini_dev12" or sr.get("arrival") != "saturate max_outstanding=2":
            errs.append("supervisor regression stream/arrival 不符")
        if sr.get("data_boundary") != "preexisting observed dev only; prospective test was not accessed":
            errs.append("supervisor regression data boundary 不符")
        try:
            sp = _resolve(repo_root, summary["path"])
            if not sp.is_file() or _sha256_file(sp) != summary["sha256"]:
                raise ValueError("run summary 缺失/SHA 漂移")
            actual = _load_json(sp)
            v = sr.get("verification") or {}
            if (actual.get("stream_id") != "impromptu/mini_dev12" or actual.get("counts", {}).get("outputs") != 12
                    or actual.get("aggregate", {}).get("event_loss") != 0
                    or actual.get("aggregate", {}).get("headline_valid") is not True
                    or not v.get("ipc_root") or v.get("executor_result") != "success"):
                raise ValueError("summary/verification semantic 不符")
        except (KeyError, OSError, ValueError) as e:
            errs.append(str(e))
        out.append(_fail(cat, "cr.supervisor_regression", "; ".join(errs)) if errs
                   else _ok(cat, "cr.supervisor_regression"))

    # D64：input_provenance（vLLM/SGLang 预计算输入 ↔ bound stream 交叉绑定）
    out += _check_input_provenance(cat, repo_root, cr.get("input_provenance") or {})
    # D72：carry-forward（若 lock 声明）——机械验证 seq0 跨冻结继承合约
    if cr.get("carry_forward"):
        out += _check_carry_forward(cat, repo_root, cr.get("carry_forward"))
    return out


def _check_carry_forward(cat, repo_root, decl):
    """D72：carry-forward 工件文件+SHA 与 lock 绑定；再对当前 order 的 dry-run 物化 index 机械验证
    （receipt/summary hash、manifest/split、runtime identity、旧 commit、等价证明）→ 任一不符 fail-closed。"""
    if not isinstance(decl, dict) or "path" not in decl or "sha256" not in decl:
        return [_fail(cat, "cr.carry_forward", "缺 carry_forward.{path,sha256}")]
    p = _resolve(repo_root, decl["path"])
    if not p.is_file():
        return [_fail(cat, "cr.carry_forward", "carry-forward 工件不存在: %s" % decl["path"])]
    if _sha256_file(p) != decl["sha256"]:
        return [_fail(cat, "cr.carry_forward", "carry-forward 工件 SHA 漂移")]
    try:
        from . import campaign as camp
        idx, recs = camp.materialize_campaign(str(repo_root))   # 非 formal dry-run（不需冻结输入）
        minted = camp.verify_carry_forward(str(repo_root), idx,
                                           manifests={r["campaign_seq"]: r["manifest"] for r in recs})
    except Exception as e:  # noqa: BLE001 - 机械验证任一不符即 fail-closed
        return [_fail(cat, "cr.carry_forward", "机械验证失败: %s" % e)]
    if [m.get("campaign_seq") for m in minted] != camp.CARRY_FORWARD_SEQS:
        return [_fail(cat, "cr.carry_forward", "carry-forward 未产出严格 {seq0..141} carried receipt")]
    return [_ok(cat, "cr.carry_forward",
                "{seq0..141} carry-forward 机械验证通过（receipt/summary/manifest/split/runtime/run identity/D81 measurement-path attestation）")]


def _check_input_provenance(cat, repo_root, ip):
    """D64：每个冻结输入 provenance 文件存在+SHA，且 source_stream_sha256 / frame_count 与对应
    workload 的 bound split stream 完全一致（cross-field binding 机械验证）。"""
    out = []
    if "impromptu_test" not in ip:
        return [_fail(cat, "cr.input_provenance", "缺 input_provenance.impromptu_test（vLLM/SGLang 需要）")]
    decl = ip["impromptu_test"]
    if not isinstance(decl, dict) or "path" not in decl or "sha256" not in decl:
        return [_fail(cat, "cr.input_provenance", "impromptu_test 缺 {path,sha256}")]
    p = _resolve(repo_root, decl["path"])
    if not p.is_file():
        return [_fail(cat, "cr.input_provenance", "provenance 文件不存在: %s" % decl["path"])]
    if _sha256_file(p) != decl["sha256"]:
        return [_fail(cat, "cr.input_provenance", "provenance SHA 漂移")]
    try:  # 从冻结的 impromptu ledger 直接读 bound test stream 的 sha/n_frames（不重算磁盘）
        prov = _load_json(p)
        ledger = _load_yaml(_resolve(repo_root, "manifests/m6_split_ledger_impromptu.yaml"))
        name = ledger["splits"]["test"]["realized_by"][0]
        st = next(s for s in ledger["streams"] if s.get("name") == name)
    except Exception as e:  # noqa: BLE001
        return [_fail(cat, "cr.input_provenance", "无法核验（缺 impromptu ledger?）: %s" % e)]
    if prov.get("source_stream_sha256") != st.get("sha256"):
        out.append(_fail(cat, "cr.input_provenance", "source_stream_sha256 与 bound test stream 不符"))
        return out
    if prov.get("source_frame_count") != st.get("n_frames"):
        out.append(_fail(cat, "cr.input_provenance", "frame_count %s != bound %s"
                         % (prov.get("source_frame_count"), st.get("n_frames"))))
        return out
    # D65：重算实际 inputs 目录（目录/文件数/内容 SHA/processor fp/frame IDs），非仅信 JSON
    from . import launcher as lch
    ierr = lch.verify_precomputed_inputs(prov, expected_stream_sha256=st.get("sha256"),
                                         expected_frame_count=st.get("n_frames"))
    if ierr:
        out.append(_fail(cat, "cr.input_actual", "实物 inputs 核验失败: %s" % "; ".join(ierr[:3])))
    else:
        out.append(_ok(cat, "cr.input_actual", "impromptu_test %s frames verified" % st.get("n_frames")))
    return out


def check_readiness(repo_root, lock, workload, matrix=None):
    """跑全部七类检查，返回 Check 列表。lock/matrix 为 None（缺失/不可解析）时 fail-closed。

    matrix 缺省时按 lock.run_matrix.path 从 repo_root 读取；读不到则以 None 传入（相关检查 FAIL）。
    """
    if workload not in WORKLOADS:
        raise ValueError("未知 workload: %r（须取自 %s）" % (workload, WORKLOADS))

    if matrix is None and lock and (lock.get("run_matrix") or {}).get("path"):
        mpath = _resolve(repo_root, lock["run_matrix"]["path"])
        if mpath.is_file():
            try:
                matrix = _load_yaml(mpath)
            except (OSError, yaml.YAMLError):
                matrix = None

    checks = []
    checks += _check_registry(matrix, workload)
    checks += _check_split(repo_root, lock, workload, matrix)
    checks += _check_run_matrix_hash(repo_root, lock, matrix)
    checks += _check_order_file(repo_root, lock)
    checks += _check_statistics(matrix)
    checks += _check_golden_eval_obs(repo_root, lock, workload)
    checks += _check_gpu_disk_env(repo_root, lock, workload)
    return checks


def category_status(checks):
    """按七类聚合：category -> bool（该类全通过）。"""
    status = {c: True for c in CATEGORIES}
    for c in checks:
        status[c.category] = status.get(c.category, True) and c.ok
    return status


def passed(checks):
    return all(c.ok for c in checks)


def load_lock(path):
    """读 readiness lock；缺失或不可解析都返回 None（→ fail-closed），不抛。"""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return _load_yaml(p)
    except (OSError, yaml.YAMLError):
        return None


# ---- readiness lock 生成（§9 全工件枚举 + 冻结 SHA）----

# 每 workload 的 golden/evaluator/observability/gpu_lock/disk 语义（引用既有 decision）。
# status 须为 "available" 或 "unavailable_*"（cat-6 fail-closed）。
# 每 available 状态绑定一个实际存在且已 committed 的 evidence/provenance manifest（build_lock 冻结其
# SHA）；unavailable 只用精确白名单 token + decision。minddrive observability 机器可读 F4-partial。
LOCK_WORKLOAD_META = {
    "impromptu": {
        "golden": {"status": "available", "evidence": "manifests/impromptu_adapter_golden.yaml",
                   "ref": "impromptu/adapter_golden + native_code hf golden (C1)"},
        "evaluator": {"status": "available", "evidence": "manifests/m1b_impromptu_hf_accept.yaml",
                      "ref": "HF serving golden backend acceptance；C1 唯一载体"},
        "observability": {"status": "available", "evidence": "manifests/impromptu_mini_microscope.yaml",
                          "taps": ["L0", "L1", "L2", "nsight"]},
    },
    "simlingo": {
        "golden": {"status": "available", "evidence": "manifests/m3_simlingo_mini.yaml",
                   "ref": "simlingo/mini golden (D24 Plan B live)"},
        "evaluator": {"status": "available", "evidence": "manifests/m3_simlingo_plan_b_calibration.yaml",
                      "ref": "Plan B live native absolute latency (D24)"},
        "observability": {"status": "available", "evidence": "manifests/m3_simlingo_mini_microscope.yaml",
                          "taps": ["L0", "L1", "L2", "nsight"]},
    },
    "safeauto": {
        "golden": {"status": "available", "evidence": "manifests/m4_safeauto_online_clip_golden.yaml",
                   "ref": "bddx_clip_golden repaired-native (D30/D38)"},
        "evaluator": {"status": "unavailable_no_vendored_coco_caption_D33", "decision": ["D33"],
                      "ref": "官方 BDD-X evaluator 缺 vendored COCO-caption 物料 (D33)；D35 carve-out 下描述性系统测量不依赖它"},
        "observability": {"status": "available",
                          "evidence": "manifests/m4_safeauto_online_realistic_microscope.yaml",
                          "taps": ["L0", "L1", "L2", "nsight"]},
    },
    "minddrive": {
        "golden": {"status": "available", "evidence": "manifests/m4b_minddrive_open_loop_l1_wiring.yaml",
                   "ref": "L1 direct golden + K=3 closed-loop golden (D43/D53)"},
        "evaluator": {"status": "available",
                      "evidence": "manifests/m4b_minddrive_open_loop_service_production.yaml",
                      "ref": "released open-loop test.py service profile (D51/D52)"},
        "observability": {"status": "available",
                          "evidence": "manifests/m4b_minddrive_open_loop_service_microscope.yaml",
                          "coverage": "partial",
                          "available_taps": ["L0", "L1", "L2", "nsight", "expert_token"],
                          "unavailable_taps": ["kv_cache", "prefix_cache"], "decision": ["D56"]},
    },
}


def build_lock(repo_root, env_path="manifests/m6_env_snapshot.json", skip_env_snapshot=False):
    """组装 readiness lock（m6_readiness_lock_v2）：枚举 §9 全工件 + campaign_readiness + 冻结 SHA-256。

    默认先取 env 快照（要求 git 干净 → git_dirty=false）写入 env_path；``skip_env_snapshot=True`` 时
    复用已写好的 env（两阶段 re-freeze：干净 A″ 上先单独取 env，再重生成 final preflight，最后统一 sha）。
    """
    import json
    import shutil
    from . import env as env_mod

    root = Path(repo_root)
    epath = root / env_path
    if not skip_env_snapshot:
        snap = env_mod.snapshot(str(root))
        epath.parent.mkdir(parents=True, exist_ok=True)
        epath.write_text(json.dumps(snap, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def rel_sha(rel):
        return {"path": rel, "sha256": _sha256_file(root / rel)}

    def status_block(spec):
        b = {"status": spec["status"]}
        if spec["status"] == "available":
            b["evidence"] = rel_sha(spec["evidence"])   # 绑定实际 committed evidence + 冻结 SHA
        for k in ("ref", "taps", "coverage", "available_taps", "unavailable_taps", "decision"):
            if k in spec:
                b[k] = spec[k]
        return b

    usage = shutil.disk_usage(str(root))
    # D3：budget_gb 是项目硬预算 659GB（非物理分区容量，后者单列 filesystem_total_gb）。
    disk = {"budget_gb": FROZEN_DISK_BUDGET_GB, "headroom_gb": round(usage.free / 1e9),
            "filesystem_total_gb": round(usage.total / 1e9), "decision": "D3"}

    lock = {
        "schema": "m6_readiness_lock_v2",
        "generated": "M6-readiness lock v2 (ready.build_lock; D62 campaign_readiness)",
        "preregistration": rel_sha(PREREG_PATH),
        "run_matrix": rel_sha("manifests/m6_run_matrix.yaml"),
        "order_file": {**rel_sha("manifests/m6_execution_order.yaml"), "seed": RANDOMIZATION_SEED},
        "campaign_readiness": {   # D62/D64：全局（不在四 workload 下重复）
            "preflight": rel_sha("manifests/m6_preflight_evidence.json"),
            "shadow_smoke": rel_sha("manifests/m6_shadow_smoke_evidence.json"),
            "disk_peak": rel_sha("manifests/m6_disk_peak_estimate.json"),
            "timeout_policy": rel_sha("manifests/m6_timeout_policy.json"),
            "protocol_failure_quarantine": rel_sha("manifests/m6_protocol_failure_quarantine.yaml"),
            "supervisor_regression": rel_sha("manifests/m6_d67_observed_hf_sat2_evidence.json"),
            "input_provenance": {   # D64：vLLM/SGLang 预计算输入 ↔ bound stream 交叉绑定
                "impromptu_test": rel_sha("manifests/m6_impromptu_test_inputs_provenance.json"),
            },
        },
        "workloads": {},
    }
    # D72：carry-forward 工件（存在则纳入 lock，ready 机械验证 seq0 跨冻结继承）
    if (root / "manifests/m6_carry_forward.yaml").is_file():
        lock["campaign_readiness"]["carry_forward"] = rel_sha("manifests/m6_carry_forward.yaml")
    for wl in WORKLOADS:
        meta = LOCK_WORKLOAD_META[wl]
        lock["workloads"][wl] = {
            "split_ledger": rel_sha("manifests/m6_split_ledger_%s.yaml" % wl),
            "golden": status_block(meta["golden"]), "evaluator": status_block(meta["evaluator"]),
            "observability": status_block(meta["observability"]),
            "gpu_lock": {"mechanism": "cuda_visible_devices_single_gpu_exclusive",
                         "device_ids": [0], "clock_lock": "nvidia-smi -lgc 2400 (M0b S4)"},
            "disk": dict(disk),
            "env_provenance": rel_sha(env_path),
        }
    return lock
