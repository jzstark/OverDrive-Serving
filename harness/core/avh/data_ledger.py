"""M6-readiness ③：四 workload split 清单 + 三级数据用途台账（M6_PREREGISTRATION §6）。

**只读盘点 + 登记**：对**已存在**的真实 stream 计算内容 SHA-256、冻结 scene/route/clip ID，
把四个 role split（adapter_golden/calibration/dev/test）定义为**已有流之上的 ID 清单**（本阶段
不新建 stream，split=ID 集合，帧由现有流实现），自动证明 available split 两两不重叠。

**分阶段授权护栏（用户 2026-08-11）**：
- 无法从本地已有物料确定得到的 split 一律标 `pending_build_*`，不得用替代数据填满。
- 已被 dev/debug/golden 观察过的数据**不得**改名 prospective_unseen_test；无真正未观察数据时
  test 保持 pending。
- MindDrive 既有 2295/3B/full-220 默认 `preexisting_observed_exploratory`；SafeAuto/SimLingo 继续
  继承既有 D 系列限制，不因 ③ 放宽。

角色→ID 指派编码为常量（引用 decision），ID/hash 由本模块从真实流计算——不手填。
"""

import hashlib
import json
import os
import random
import re

import yaml

from . import stream as stream_mod

DATA_USE_TIERS = {
    "prospective_unseen_test",
    "prior_preregistered_evidence",
    "preexisting_observed_exploratory",
}
SPLIT_NAMES = ("adapter_golden", "calibration", "dev", "test")
WORKLOADS = ("impromptu", "simlingo", "safeauto", "minddrive")
PENDING_STATUSES = ("pending_build_local", "pending_build_download", "pending_build")

# 已存在的 canonical 流（不含 run 内嵌的 wiring smoke 流）。绝对/~ 路径 = 本机 gitignore 大数据。
CANONICAL_STREAMS = {
    "impromptu": {
        "mini": "~/overdrive_data/streams/impromptu/mini",
        "sweeps": "~/overdrive_data/streams/impromptu/sweeps",
        "full": "~/overdrive_data/streams/impromptu/full",
        "m6_test": "~/overdrive_data/streams/impromptu/m6-test",
    },
    "simlingo": {"mini": "~/overdrive_data/streams/simlingo/mini",
                 "m6_calibration": "~/overdrive_data/streams/simlingo/m6-calibration",
                 "m6_dev": "~/overdrive_data/streams/simlingo/m6-dev",
                 "m6_test": "~/overdrive_data/streams/simlingo/m6-test"},
    "safeauto": {
        "clip_golden": "streams/safeauto/bddx_clip_golden",
        "offline_eval": "streams/safeauto/bddx_offline_eval",
        "m6_dev": "~/overdrive_data/streams/safeauto/m6-dev",   # D61 canonical dev-only 子流
    },
    "minddrive": {
        "open_loop_2295": "runs/streams/minddrive_open_loop_processed_infos2295_source_time_unavailable",
        "m6_dev": "~/overdrive_data/streams/minddrive/m6-dev",   # D61 canonical dev-only 子流
    },
}

# 四 role split 的角色→ID 指派。available split 用 ids 源（explicit / all_scenes_of /
# scenes_of_minus）；无本地物料者标 pending_* + reason。tier 保守，全部遵护栏。
SPLIT_PLAN = {
    "impromptu": {
        "adapter_golden": {"ids": ["scene-0103"], "data_use": "preexisting_observed_exploratory",
                           "realized_by": ["mini", "sweeps"],
                           "note": "M1-M3 golden/dev12 场景；已观察"},
        "calibration": {"ids": ["scene-0553"], "data_use": "preexisting_observed_exploratory",
                        "realized_by": ["mini", "sweeps"], "note": "已观察；档位任意但已冻结"},
        "dev": {"ids": ["scene-0796", "scene-0916", "scene-1077"],
                "data_use": "preexisting_observed_exploratory", "realized_by": ["mini", "sweeps"],
                "note": "scene-1077 仅 sweeps 含；均已观察"},
        "test": {"audit_test": {"path": "manifests/m6_impromptu_scene_audit.yaml"},
                 "data_use": "prospective_unseen_test", "realized_by": ["m6_test"],
                 "note": "A1（D2d）nuScenes trainval keyframes 已建 full/test 流；test = 全部 val keyframe "
                         "scene 剔除历史已观察 mini/sweeps/dev12（held-out）；已建流未运行模型（D58/D59）"},
    },
    "simlingo": {
        "adapter_golden": {"ids": ["Town13_Rep0_2157_route0_01_11_12_49_08"],
                           "data_use": "preexisting_observed_exploratory", "realized_by": ["mini"],
                           "note": "M3 mini golden+AB calibration route；已观察（D24 限制继承）"},
        "calibration": {"src": {"simlingo_audit": "calibration"},
                        "data_use": "preexisting_observed_exploratory", "realized_by": ["m6_calibration"],
                        "gate_eligible": False,
                        "note": "D60：D59 candidate C 的 10 route，冻结时属 never_observed，保留作 calibration；"
                                "gate_eligible=false，即使当前未运行也不作正式效果证据（cal/dev 输出将影响校准/开发，"
                                "故不预标 prior_preregistered_evidence；若某 run 确证协议/阈值预冻结且输出未用于调参，"
                                "可将该 run 单独登记 prior_preregistered_evidence，不提前升格整个 split）"},
        "dev": {"src": {"simlingo_audit": "dev"},
                "data_use": "preexisting_observed_exploratory", "realized_by": ["m6_dev"],
                "gate_eligible": False,
                "note": "D60：D59 candidate C 的 40 route，冻结时属 never_observed，保留作 development；"
                        "gate_eligible=false，即使当前未运行也不作正式效果证据（见 calibration 说明）"},
        "test": {"audit_test": {"path": "manifests/m6_simlingo_route_audit.yaml"},
                 "data_use": "prospective_unseen_test", "realized_by": ["m6_test"],
                 "note": "D59 candidate C 的 never-observed 100 route（held-out）；已建流未运行模型（D58/D59）"},
    },
    "safeauto": {
        "adapter_golden": {"src": {"all_scenes_of": "clip_golden"},
                           "data_use": "preexisting_observed_exploratory", "realized_by": ["clip_golden"],
                           "note": "8-clip golden（D30/D38 repaired-native 语义）；已观察"},
        "dev": {"src": {"scenes_of_minus": ["offline_eval", "adapter_golden"]},
                "data_use": "preexisting_observed_exploratory", "realized_by": ["m6_dev"],
                "note": "eval 511 scene 去掉 8 golden = 503 dev scene；D61 canonical dev-only 子流 m6-dev；M4 已观察（D35）"},
        "calibration": {"special": "not_applicable", "token": "not_applicable_D35_carveout",
                        "decision": ["D35"], "claim_scope": "descriptive_only_D35",
                        "reason": "D35 carve-out：SafeAuto M6 只承担 F1_weak+描述性 F2，无预注册 calibration"},
        "test": {"special": "not_applicable", "token": "not_applicable_D35_carveout",
                 "decision": ["D35"], "claim_scope": "descriptive_only_D35",
                 "reason": "D35 carve-out + D32/D33 source-time/evaluator 缺口未解；不承担需 test 的 F3/F5/quality"},
    },
    "minddrive": {
        "adapter_golden": {"ids": ["v1/AccidentTwoWays_Town12_Route1444_Weather0"],
                           "data_use": "preexisting_observed_exploratory", "realized_by": ["open_loop_2295"],
                           "note": "D43 L1 golden scene（smoke8 source_seq 0-7）；已观察"},
        "calibration": {"ids": ["v1/Accident_Town03_Route156_Weather0"],
                        "data_use": "preexisting_observed_exploratory", "realized_by": ["open_loop_2295"],
                        "note": "确定性：golden 之后 sorted 首个已观察 scene"},
        "dev": {"src": {"scenes_of_stream_minus_splits":
                        ["open_loop_2295", ["adapter_golden", "calibration"]]},
                "data_use": "preexisting_observed_exploratory", "realized_by": ["m6_dev"],
                "note": "2295 其余 8 scene；D61 canonical dev-only 子流 m6-dev；D51 已观察；护栏 exploratory"},
        "test": {"special": "unavailable",
                 "token": "unavailable_no_prospective_unseen_stream_D41_D56",
                 "decision": ["D41", "D56"], "data_use": "preexisting_observed_exploratory",
                 "claim_scope": "descriptive_only", "bound_split": "dev",
                 "reason": "本地无合格未观察物料；D41 禁下载 220-route；2295/3B/full-220 不得作 "
                           "prospective test（descriptive_only，绑 dev）"},
    },
}

# fail-closed 特殊状态白名单：只有精确 (workload, split) → {token, 必需 decision 引用, 必需字段}
# 组合可用 unavailable/not_applicable；任意 unavailable_*/not_applicable_* 不得绕过（D58）。
SPECIAL_STATUS_ALLOWLIST = {
    ("minddrive", "test"): {
        "status": "unavailable", "token": "unavailable_no_prospective_unseen_stream_D41_D56",
        "required_decisions": {"D41", "D56"},
        "required_fields": {"data_use": "preexisting_observed_exploratory",
                            "claim_scope": "descriptive_only", "bound_split": "dev"},
    },
    ("safeauto", "calibration"): {
        "status": "not_applicable", "token": "not_applicable_D35_carveout",
        "required_decisions": {"D35"}, "required_fields": {"claim_scope": "descriptive_only_D35"},
    },
    ("safeauto", "test"): {
        "status": "not_applicable", "token": "not_applicable_D35_carveout",
        "required_decisions": {"D35"}, "required_fields": {"claim_scope": "descriptive_only_D35"},
    },
}


def _resolve(repo_root, path):
    p = os.path.expanduser(path)
    return p if os.path.isabs(p) else os.path.join(repo_root, p)


def _scene_ids(frames):
    return sorted({f["scene_id"] for f in frames})


def ids_sha256(ids):
    """ID 列表的稳定内容 hash（排序后 JSON）——split/audit 集合的冻结指纹。"""
    return hashlib.sha256(
        json.dumps(sorted(ids), ensure_ascii=False).encode("utf-8")).hexdigest()


def _sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def register_stream(repo_root, dir_path):
    """读现有流，返回 {dir, exists, sha256(内容), n_frames, scene_count, scene_ids/scene_ids_sha256, meta}。"""
    resolved = _resolve(repo_root, dir_path)
    rec = {"dir": dir_path, "resolved": resolved}
    if not os.path.isfile(os.path.join(resolved, "stream.yaml")):
        rec["exists"] = False
        return rec
    s = stream_mod.load_file_stream(resolved)
    frames = s["frames"]
    scenes = _scene_ids(frames)
    rec.update({
        "exists": True,
        "sha256": stream_mod.stream_hash(frames),
        "stored_stream_hash": s.get("stream_hash"),
        "n_frames": len(frames),
        "dataset": s.get("dataset"),
        "revision": s.get("revision"),
        "purpose": s.get("purpose"),
        "source_time_unavailable": s.get("source_time_unavailable"),
        "scene_count": len(scenes),
    })
    if len(scenes) <= 32:
        rec["scene_ids"] = scenes
    else:
        rec["scene_count_only"] = True
        rec["scene_ids_sha256"] = hashlib.sha256(
            json.dumps(scenes, ensure_ascii=False).encode("utf-8")).hexdigest()
    return rec


def _stream_scene_set(registered, name):
    """从磁盘取该流的完整 scene 集（不受 inventory 32-scene 内联上限限制）。"""
    r = registered[name]
    if not r.get("exists"):
        raise ValueError("stream %s 不存在，无法取 scene 集" % name)
    s = stream_mod.load_file_stream(r["resolved"])
    return set(_scene_ids(s["frames"]))


SIMLINGO_AUDIT_REL = "manifests/m6_simlingo_route_audit.yaml"


def _load_simlingo_audit(repo_root):
    with open(_resolve(repo_root, SIMLINGO_AUDIT_REL), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _resolve_split_ids(spec, registered, resolved_splits, repo_root):
    """把 split 的 ids 源解析成显式 ID 列表。"""
    if "ids" in spec:
        return list(spec["ids"])
    src = spec["src"]
    if "all_scenes_of" in src:
        return sorted(_stream_scene_set(registered, src["all_scenes_of"]))
    if "scenes_of_minus" in src:
        base, minus_split = src["scenes_of_minus"]
        return sorted(_stream_scene_set(registered, base) - set(resolved_splits[minus_split]["ids"]))
    if "scenes_of_stream_minus_splits" in src:
        base, minus_splits = src["scenes_of_stream_minus_splits"]
        excluded = set()
        for name in minus_splits:
            excluded |= set(resolved_splits[name]["ids"])
        return sorted(_stream_scene_set(registered, base) - excluded)
    if "simlingo_audit" in src:   # 从冻结 audit 工件取 candidate C 的 role 划分 ID
        return list(_load_simlingo_audit(repo_root)["selected"][src["simlingo_audit"]]["ids"])
    raise ValueError("未知 ids 源: %s" % src)


def build_ledger(repo_root, workload):
    """构一个 workload 的 split ledger（m6_split_ledger_v1）。"""
    registered = {name: register_stream(repo_root, path)
                  for name, path in CANONICAL_STREAMS[workload].items()}

    splits = {}
    for name in SPLIT_NAMES:
        spec = SPLIT_PLAN[workload][name]
        if spec.get("status") in PENDING_STATUSES:
            splits[name] = {"status": spec["status"], "reason": spec["reason"]}
            continue
        if spec.get("special") in ("unavailable", "not_applicable"):
            entry = {"status": spec["special"], "ids": [], "token": spec["token"],
                     "decision": list(spec["decision"]), "reason": spec["reason"]}
            for k in ("data_use", "claim_scope", "bound_split"):
                if k in spec:
                    entry[k] = spec[k]
            splits[name] = entry
            continue
        if spec.get("audit_test"):   # prospective test：ids + observation_audit 均从冻结 audit 工件生成
            audit_rel = spec["audit_test"]["path"]
            with open(_resolve(repo_root, audit_rel), encoding="utf-8") as fh:
                audit = yaml.safe_load(fh)
            ids = list(audit["selected"]["test"]["ids"])
            entry = {"status": "available", "ids": ids, "id_count": len(ids),
                     "data_use": "prospective_unseen_test", "realized_by": spec.get("realized_by", []),
                     "observation_audit": {
                         "path": audit_rel,
                         "sha256": _sha256_file(_resolve(repo_root, audit_rel)),
                         "candidate_ids_sha256": audit["candidate"]["sha256"],
                         "observed_ids_sha256": audit["observed"]["sha256"],
                         "never_observed_ids_sha256": audit["never_observed"]["sha256"],
                         "selected_ids_sha256": audit["selected"]["test"]["sha256"]}}
            if spec.get("note"):
                entry["note"] = spec["note"]
            splits[name] = entry
            continue
        ids = _resolve_split_ids(spec, registered, splits, repo_root)
        entry = {"status": "available", "ids": ids, "id_count": len(ids),
                 "data_use": spec["data_use"], "realized_by": spec.get("realized_by", [])}
        if "gate_eligible" in spec:
            entry["gate_eligible"] = spec["gate_eligible"]
        if spec.get("note"):
            entry["note"] = spec["note"]
        splits[name] = entry

    # 不重叠证明：available split 两两不相交
    avail = {n: set(s["ids"]) for n, s in splits.items() if s.get("status") == "available"}
    overlaps = []
    names = list(avail)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = avail[a] & avail[b]
            if inter:
                overlaps.append({"pair": [a, b], "intersection": sorted(inter)[:5]})

    ordered_splits = {n: splits[n] for n in SPLIT_NAMES}
    ledger = {
        "schema": "m6_split_ledger_v1",
        "workload": workload,
        "generated": "2026-08-11 M6-readiness ③ read-only inventory",
        "streams": [{"name": n, **r} for n, r in registered.items()],
        "splits": ordered_splits,
        "non_overlap": {
            "available_splits": sorted(avail),
            "disjoint": not overlaps,
            "overlaps": overlaps,
        },
        "pending": [n for n in SPLIT_NAMES if splits[n].get("status") in PENDING_STATUSES],
    }
    return ledger


def _verify_special_status(workload, split, s):
    """fail-closed：unavailable/not_applicable 只允许 SPECIAL_STATUS_ALLOWLIST 的精确组合（D58）。"""
    errors = []
    allowed = SPECIAL_STATUS_ALLOWLIST.get((workload, split))
    if allowed is None:
        return ["%s/%s 不在特殊状态白名单，禁止 %s（D58 fail-closed）"
                % (workload, split, s.get("status"))]
    if s.get("status") != allowed["status"]:
        errors.append("%s/%s status 应为 %s" % (workload, split, allowed["status"]))
    if s.get("token") != allowed["token"]:
        errors.append("%s/%s token 必须精确为 %s（不接受任意 %s_*）"
                      % (workload, split, allowed["token"], s.get("status")))
    if s.get("ids") != []:
        errors.append("%s/%s 的 %s split 必须 ids: []" % (workload, split, s.get("status")))
    decl = set(s.get("decision") or [])
    if not allowed["required_decisions"] <= decl:
        errors.append("%s/%s 必须引用 decision %s" % (workload, split, sorted(allowed["required_decisions"])))
    for k, v in allowed["required_fields"].items():
        if s.get(k) != v:
            errors.append("%s/%s 必须 %s=%s" % (workload, split, k, v))
    if not s.get("reason"):
        errors.append("%s/%s 缺 reason" % (workload, split))
    return errors


AUDIT_REQUIRED_FIELDS = ("path", "sha256", "candidate_ids_sha256", "observed_ids_sha256",
                         "never_observed_ids_sha256", "selected_ids_sha256")


def _verify_observation_audit(name, split, repo_root):
    """D59：prospective_unseen_test 的 observation_audit 必须是真实文件 + 集合关系机械校验，
    不接受任意非空 dict。返回问题列表。"""
    audit = split.get("observation_audit")
    if not isinstance(audit, dict) or any(k not in audit for k in AUDIT_REQUIRED_FIELDS):
        return ["%s prospective_unseen_test 的 observation_audit 缺字段（须 %s）"
                % (name, ", ".join(AUDIT_REQUIRED_FIELDS))]
    errors = []
    selected = split.get("ids") or []
    if ids_sha256(selected) != audit["selected_ids_sha256"]:
        errors.append("%s ids 的 sha 与 observation_audit.selected_ids_sha256 不一致" % name)
    if repo_root is None:
        return errors  # 无 repo_root：仅结构 + 自 sha 校验（avh ready 会带 repo_root 做全量）
    path = _resolve(repo_root, audit["path"])
    if not os.path.isfile(path):
        return errors + ["%s observation_audit 文件不存在: %s" % (name, audit["path"])]
    if _sha256_file(path) != audit["sha256"]:
        return errors + ["%s observation_audit 文件 sha 不符" % name]
    try:
        with open(path, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as e:
        return errors + ["%s observation_audit 不可解析: %s" % (name, e)]
    cand = (doc.get("candidate") or {}).get("ids") or []
    obs = (doc.get("observed") or {}).get("ids") or []
    never = (doc.get("never_observed") or {}).get("ids") or []
    # audit 文件内部自洽：记录的 hash == 重算
    for key, ids in (("candidate_ids_sha256", cand), ("observed_ids_sha256", obs),
                     ("never_observed_ids_sha256", never)):
        if audit[key] != ids_sha256(ids):
            errors.append("%s observation_audit.%s 与文件内 ID 集合不一致" % (name, key))
    sel, cset, oset = set(selected), set(cand), set(obs)
    if not sel <= cset:
        errors.append("%s test IDs 不是 candidate 子集" % name)
    if sel & oset:
        errors.append("%s test IDs 与 observed 集相交（%d）" % (name, len(sel & oset)))
    return errors


def verify_ledger(ledger, repo_root=None, require_resolved=False):
    """校验 ledger 自洽（不含对 lock 的字节-hash 校验，那由 avh ready 做）。返回问题列表。

    ``require_resolved=True``（M6-formal gate 用）：任何 pending_build_* split 一律 FAIL；只有
    available、或精确批准的 unavailable/not_applicable 才算 resolved。``avh data verify`` 用默认
    False，仅校验台账结构有效（允许 pending）。
    """
    errors = []
    if ledger.get("schema") != "m6_split_ledger_v1":
        errors.append("schema 必须为 m6_split_ledger_v1")
    splits = ledger.get("splits") or {}
    for name in SPLIT_NAMES:
        s = splits.get(name)
        if s is None:
            errors.append("缺 split: %s" % name)
            continue
        status = s.get("status")
        if status == "available":
            if s.get("data_use") not in DATA_USE_TIERS:
                errors.append("%s 的 data_use 非法: %r" % (name, s.get("data_use")))
            if not s.get("ids"):
                errors.append("%s available 但无 ids" % name)
        elif status in PENDING_STATUSES:
            if not s.get("reason"):
                errors.append("%s pending 但无 reason" % name)
            if require_resolved:
                errors.append("%s 未 resolved（%s）——M6-formal gate 不放行" % (name, status))
        elif status in ("unavailable", "not_applicable"):
            errors += _verify_special_status(ledger.get("workload"), name, s)
        else:
            errors.append("%s status 非法: %r" % (name, status))
    # 护栏（D58/D59）：prospective_unseen_test 必须附**可校验**的 observation_audit（文件+集合关系）
    for name, s in splits.items():
        if s.get("data_use") == "prospective_unseen_test":
            errors += _verify_observation_audit(name, s, repo_root)
    # available 两两不重叠
    avail = {n: set(s["ids"]) for n, s in splits.items() if s.get("status") == "available"}
    names = list(avail)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if avail[a] & avail[b]:
                errors.append("available split 重叠: %s ∩ %s" % (a, b))
    # 声明的现有流 hash 与重算一致
    for st in ledger.get("streams", []):
        if st.get("exists") and st.get("sha256") and st.get("stored_stream_hash") \
                and st["sha256"] != st["stored_stream_hash"]:
            errors.append("stream %s 内容 hash 与 stored_stream_hash 不一致" % st.get("name"))
    return errors


# ---- B1 SimLingo never-observed route 审计（D58/D59，只读、无下载）----

SIMLINGO_VAL_DIR = ("~/overdrive_data/datasets/simlingo_m3_source/data/simlingo/"
                    "validation_1_scenario/routes_validation/random_weather_seed_2_balanced_150")
# 精确 route-ID 边界（route0 后恰 5 个两位组 MM_DD_HH_MM_SS），避免贪婪 findall 过/欠匹配
SIMLINGO_ROUTE_RE = re.compile(r"Town13_Rep0_\d+_route0(?:_\d{2}){5}")
SIMLINGO_SCAN_ROOTS = ["runs", "manifests", "streams", "adapters/simlingo",
                       "~/overdrive_data/runs", "~/overdrive_data/streams/simlingo",
                       "~/overdrive_data/golden"]
SIMLINGO_SCAN_EXTS = {".yaml", ".yml", ".json", ".jsonl", ".md", ".txt", ".log", ".csv", ".py", ".xml"}
# 排除**我方选择/索引工件**本身（否则扫描会读到自己写出的候选/选中 route → 自污染、非幂等）。
# "observed" 严格指被 run/usage 观察（runs/ 事件日志、route config、golden），**而非**我方 readiness
# 索引清单（所有 `m6_*` 台账 + stream.yaml 只是对 route 的登记，不代表模型跑过）。
SIMLINGO_SCAN_EXCLUDE = {"stream.yaml"}
SIMLINGO_SCAN_EXCLUDE_PREFIX = ("m6_",)
SIMLINGO_SOURCE_ARCHIVE = ("data_simlingo_validation_1_scenario_routes_validation_"
                           "random_weather_seed_2_balanced_150_chunk_003.tar.gz")
SIMLINGO_SOURCE_ARCHIVE_SHA256 = \
    "2173527eb89012fd3a8429738090be875cff4047d2f197e032e12fd9a717bb0a"
SIMLINGO_SELECTION = {"algorithm": "seed_shuffle", "seed": 20260810, "version": 1,
                      "sizes": {"calibration": 10, "dev": 40, "test": 100}, "decision": "D59"}


def _route_index(route_id):
    m = re.search(r"Rep0_(\d+)_route0", route_id)
    return int(m.group(1)) if m else -1


def _scan_observed_routes(repo_root):
    """扫描所有可能记录 route 的文本工件，收集出现过的 route ID（已观察）。返回 (ids, file_count)。"""
    observed, scanned = set(), 0
    for root in SIMLINGO_SCAN_ROOTS:
        base = _resolve(repo_root, root)
        if not os.path.isdir(base):
            continue
        for dirpath, _dirs, files in os.walk(base):
            for fn in files:
                if os.path.splitext(fn)[1].lower() not in SIMLINGO_SCAN_EXTS:
                    continue
                if fn in SIMLINGO_SCAN_EXCLUDE or fn.startswith(SIMLINGO_SCAN_EXCLUDE_PREFIX):
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(fp) > 20 * 1024 * 1024:
                        continue
                    with open(fp, encoding="utf-8", errors="ignore") as fh:
                        text = fh.read()
                except OSError:
                    continue
                scanned += 1
                observed.update(SIMLINGO_ROUTE_RE.findall(text))
    return observed, scanned


def build_simlingo_route_audit(repo_root):
    """生成机器可复现的完整 audit 工件（全 ID + 扫描 provenance + candidate C 划分）。"""
    val_dir = os.path.expanduser(SIMLINGO_VAL_DIR)
    candidates = sorted((d for d in os.listdir(val_dir)
                         if SIMLINGO_ROUTE_RE.fullmatch(d)), key=_route_index)
    observed_all, scanned = _scan_observed_routes(repo_root)
    cand_set = set(candidates)
    observed = sorted(observed_all & cand_set, key=_route_index)   # 只记落在候选池内的已观察
    never = sorted(cand_set - set(observed), key=_route_index)
    rng = random.Random(SIMLINGO_SELECTION["seed"])
    shuffled = list(never)
    rng.shuffle(shuffled)
    sz = SIMLINGO_SELECTION["sizes"]
    cal = sorted(shuffled[:sz["calibration"]], key=_route_index)
    dev = sorted(shuffled[sz["calibration"]:sz["calibration"] + sz["dev"]], key=_route_index)
    test = sorted(shuffled[sz["calibration"] + sz["dev"]:
                  sz["calibration"] + sz["dev"] + sz["test"]], key=_route_index)
    reserved = sorted(shuffled[sz["calibration"] + sz["dev"] + sz["test"]:], key=_route_index)

    def blk(ids):
        return {"count": len(ids), "ids": ids, "sha256": ids_sha256(ids)}

    return {
        "schema": "m6_simlingo_route_audit_v1",
        "generated": "2026-08-11 D58/D59 B1 read-only never-observed audit",
        "selection": SIMLINGO_SELECTION,
        "selection_provenance": ("只用 route ID 数字索引 / town / weather config / source revision；"
                                 "未读取任何模型输出或性能。算法=data_ledger.build_simlingo_route_audit "
                                 "(seed_shuffle v1, seed 20260810)"),
        "scan": {"roots": SIMLINGO_SCAN_ROOTS, "extensions": sorted(SIMLINGO_SCAN_EXTS),
                 "route_pattern": SIMLINGO_ROUTE_RE.pattern, "scanned_file_count": scanned,
                 "excluded_basenames": sorted(SIMLINGO_SCAN_EXCLUDE),
                 "excluded_prefixes": list(SIMLINGO_SCAN_EXCLUDE_PREFIX),
                 "max_file_bytes": 20 * 1024 * 1024},
        "source": {"extracted_dir": SIMLINGO_VAL_DIR, "archive": SIMLINGO_SOURCE_ARCHIVE,
                   "archive_sha256": SIMLINGO_SOURCE_ARCHIVE_SHA256, "town": "Town13",
                   "weather_config": "random_weather_seed_2_balanced_150", "scenario": "1_scenario"},
        "candidate": blk(candidates),
        "observed": blk(observed),
        "never_observed": blk(never),
        "selected": {"plan": "C_seed20260810_shuffle", "calibration": blk(cal),
                     "dev": blk(dev), "test": blk(test), "reserved": blk(reserved)},
    }


# ---- A1 Impromptu never-observed scene 审计（D58/D59；观察集来自 M1-M3 已运行流，非文件扫描）----

IMPROMPTU_FULL_DIR = "~/overdrive_data/streams/impromptu/full"
IMPROMPTU_OBSERVED_STREAMS = ["~/overdrive_data/streams/impromptu/mini",
                              "~/overdrive_data/streams/impromptu/sweeps",
                              "~/overdrive_data/streams/impromptu/mini_dev12"]
IMPROMPTU_SOURCE_RECORD = "~/overdrive_data/datasets/nuscenes/m6_source_archives.sha256"


def build_impromptu_scene_audit(repo_root):
    """Impromptu held-out test 的 never-observed 证明：candidate=full 的 val keyframe scenes；
    observed=M1-M3 **已运行**流（mini/sweeps/dev12）的 scene 并集；test=candidate−observed（全体）。"""
    full = stream_mod.load_file_stream(os.path.expanduser(IMPROMPTU_FULL_DIR))
    candidate = sorted({f["scene_id"] for f in full["frames"]})
    observed_all = set()
    for d in IMPROMPTU_OBSERVED_STREAMS:
        p = os.path.expanduser(d)
        if os.path.isdir(p):
            observed_all |= {f["scene_id"] for f in stream_mod.load_file_stream(p)["frames"]}
    observed = sorted(observed_all)
    never = sorted(set(candidate) - observed_all)   # held-out test = 全部 never-observed val scene

    def blk(ids):
        return {"count": len(ids), "ids": ids, "sha256": ids_sha256(ids)}

    src_record = os.path.expanduser(IMPROMPTU_SOURCE_RECORD)
    return {
        "schema": "m6_impromptu_scene_audit_v1",
        "generated": "2026-08-11 A1 Impromptu held-out never-observed audit",
        "selection": {"algorithm": "all_never_observed_val_keyframe_scenes", "version": 1,
                      "decision": "D58/D59"},
        "selection_provenance": ("observed = M1-M3 已运行流（mini/sweeps/dev12）scene 并集；"
                                 "test = 全部 val keyframe scene 剔除 observed；未读取任何模型输出"),
        "source": {"test_json": "nuscenes_test.json", "revision": "v1.0-trainval",
                   "keyframe_source_record": IMPROMPTU_SOURCE_RECORD,
                   "keyframe_source_record_sha256": _sha256_file(src_record)
                   if os.path.isfile(src_record) else None,
                   "unique_images_full": len({r["path"] for f in full["frames"]
                                              for r in f["sensor_refs"]})},
        "candidate": blk(candidate),
        "observed": blk(observed),
        "never_observed": blk(never),
        "selected": {"plan": "all_never_observed", "test": blk(never)},
    }


def build_inventory(repo_root):
    """四 workload 的只读数据盘点（所有现有 canonical 流 + 指纹）。"""
    inv = {"schema": "m6_data_inventory_v1", "generated": "2026-08-11 M6-readiness ③",
           "workloads": {}}
    for wl in WORKLOADS:
        inv["workloads"][wl] = [{"name": n, **register_stream(repo_root, p)}
                                for n, p in CANONICAL_STREAMS[wl].items()]
    return inv


def write_yaml(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(obj, fh, allow_unicode=True, sort_keys=False)


def load_ledger(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
