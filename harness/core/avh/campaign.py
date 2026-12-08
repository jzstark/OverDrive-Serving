"""M6 campaign control plane（D61 ③）。

**commit 1：canonical split builder + exact-set 校验。** 精确 split 子流**只构建一次、冻结一次**，
所有对应 run 共享（不每个 order entry 重建）。每条子流必须证明：
``actual_scene_ids == ledger.ids``、``missing == ∅``、``extra == ∅``、``stream_hash == stored_hash``。

- Impromptu / SimLingo：绑定 split = **test**，直接复用已建 `m6-test`，**只验证不重建**。
- SafeAuto：绑定 split = **dev**，一次性从 2123-frame `offline_eval` 派生 dev-only 503-scene 子流。
- MindDrive：绑定 split = **dev**，一次性从 2295-frame 流派生 dev-only 8-scene 子流。
"""

import hashlib
import json
import os
import re
import traceback

import yaml

from . import data_ledger as dl
from . import manifest as manifest_mod
from . import stream as stream_mod

# run matrix 冻结的 production 绑定 split（data_split）。
BOUND_SPLIT = {"impromptu": "test", "simlingo": "test", "safeauto": "dev", "minddrive": "dev"}

# 每 (workload, split) 的 canonical 子流规格：verify_existing 复用已建流；derive 从 source 派生。
CANONICAL_SPLIT_SPEC = {
    ("impromptu", "test"): {"mode": "verify_existing", "stream": "m6_test"},
    ("simlingo", "test"): {"mode": "verify_existing", "stream": "m6_test"},
    ("safeauto", "dev"): {"mode": "derive", "source": "offline_eval",
                          "out": "~/overdrive_data/streams/safeauto/m6-dev",
                          "stream_id": "safeauto/m6-dev"},
    ("minddrive", "dev"): {"mode": "derive", "source": "open_loop_2295",
                           "out": "~/overdrive_data/streams/minddrive/m6-dev",
                           "stream_id": "minddrive/m6-dev"},
}


def _ledger_split_ids(repo_root, workload, split):
    ledger = dl.build_ledger(repo_root, workload)
    return set(ledger["splits"][split]["ids"]), ledger


def _exact_set(actual, expected):
    a, e = set(actual), set(expected)
    return {"ok": a == e, "count": len(a), "expected": len(e),
            "missing": sorted(e - a)[:5], "extra": sorted(a - e)[:5]}


def prepare_split_stream(repo_root, workload, split):
    """构建或校验一个 split 的 canonical 子流，返回 exact-set 证明 dict（不改 ledger）。"""
    spec = CANONICAL_SPLIT_SPEC.get((workload, split))
    if spec is None:
        raise ValueError("无 (%s,%s) 的 canonical split 规格" % (workload, split))
    expected, ledger = _ledger_split_ids(repo_root, workload, split)

    if spec["mode"] == "verify_existing":
        sdir = os.path.expanduser(dl.CANONICAL_STREAMS[workload][spec["stream"]])
        s = stream_mod.load_file_stream(sdir)
        actual = sorted({f["scene_id"] for f in s["frames"]})
        rehash = stream_mod.stream_hash(s["frames"])
        stored = next((st.get("sha256") for st in ledger["streams"]
                       if st.get("name") == spec["stream"]), None)
        res = {"workload": workload, "split": split, "mode": "verified_existing",
               "dir": sdir, "n_frames": len(s["frames"]), "stream_hash": rehash,
               "stream_hash_matches_ledger": rehash == stored,
               "exact_set": _exact_set(actual, expected)}
        res["ok"] = res["exact_set"]["ok"] and res["stream_hash_matches_ledger"]
        return res

    # derive
    src_dir = os.path.expanduser(dl.CANONICAL_STREAMS[workload][spec["source"]])
    source = stream_mod.load_file_stream(src_dir)
    out_dir = os.path.expanduser(spec["out"])
    _, actual, shash = stream_mod.subset_by_scenes(
        source, out_dir, expected, stream_id=spec["stream_id"],
        purpose="m6_%s_%s_canonical_split" % (workload, split),
        split_definition={"role": split, "derived_from": spec["source"],
                          "scene_count": len(expected), "selection": "exact ledger %s ids" % split,
                          "boundary": "canonical split sub-stream; built once, frozen once (D61)"})
    exact = _exact_set(actual, expected)
    return {"workload": workload, "split": split, "mode": "derived", "dir": out_dir,
            "n_frames": sum(1 for f in source["frames"] if f["scene_id"] in expected),
            "stream_hash": shash, "exact_set": exact, "ok": exact["ok"]}


def prepare_bound_splits(repo_root, do_build=True):
    """对四 workload 的绑定 split 构建/校验 canonical 子流。do_build=False 时 derive 也只在内存校验。"""
    results = []
    for wl in dl.WORKLOADS:
        split = BOUND_SPLIT[wl]
        results.append(prepare_split_stream(repo_root, wl, split))
    return results


# ---- commit 2：explicit cell registry + pure materializer ----

ORDER_PATH = "manifests/m6_execution_order.yaml"

# 每个 schedulable cell 显式绑定 base manifest 模板 / runtime / launcher / 期望 (mode,backend,scale)。
# 未知 cell、或 order 的 backend/scale/mode 与此不符 → 立即失败（不按字符串猜）。
CELL_REGISTRY = {
    "impromptu.open_loop_replay.hf.na": {
        "base_manifest": "manifests/m1b_impromptu_hf_sweep_dev.yaml",
        "runtime": "impromptu_hf", "launcher": "subprocess_fresh",
        "execution_mode": "open_loop_replay", "backend": "hf", "scale": None},
    "impromptu.open_loop_replay.vllm.na": {
        "base_manifest": "manifests/m1b_impromptu_vllm_sweep_dev.yaml",
        "runtime": "impromptu_vllm", "launcher": "subprocess_fresh",
        "execution_mode": "open_loop_replay", "backend": "vllm", "scale": None},
    "impromptu.open_loop_replay.sglang.na": {
        "base_manifest": "manifests/m1b_impromptu_sglang_sweep_dev.yaml",
        "runtime": "impromptu_sglang", "launcher": "subprocess_fresh",
        "execution_mode": "open_loop_replay", "backend": "sglang", "scale": None},
    "simlingo.open_loop_replay.plan_a_replay.na": {
        "base_manifest": "manifests/m3_simlingo_mini.yaml",
        "runtime": "simlingo", "launcher": "subprocess_fresh",
        "execution_mode": "open_loop_replay", "backend": "plan_a_replay", "scale": None},
    "safeauto.online_realistic.online_realistic.na": {
        "base_manifest": "manifests/m4_safeauto_online_realistic.yaml",
        "runtime": "safeauto", "launcher": "subprocess_fresh",
        "execution_mode": "online_realistic", "backend": "online_realistic", "scale": None},
    "minddrive.open_loop_replay.native.0p5B": {
        "base_manifest": "manifests/m4b_minddrive_open_loop_service_production.yaml",
        "runtime": "minddrive_container", "launcher": "docker_fresh",
        "execution_mode": "open_loop_replay", "backend": "native", "scale": "0.5B"},
    "minddrive.open_loop_replay.native.3B": {
        "base_manifest": "manifests/m4b_minddrive_open_loop_service_production_3B.yaml",
        "runtime": "minddrive_container", "launcher": "docker_fresh",
        "execution_mode": "open_loop_replay", "backend": "native", "scale": "3B"},
}


def _canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def bound_split_stream(repo_root, workload):
    """从**实际提交的** split ledger 取绑定 split 的 canonical 子流，并从磁盘**重算** scene ID /
    帧数 / SHA，fail-closed 核验与 ledger 一致。返回 {name,dir,sha256,n_frames,split,ids}。"""
    ledger_path = os.path.join(repo_root, "manifests", "m6_split_ledger_%s.yaml" % workload)
    with open(ledger_path, encoding="utf-8") as fh:
        ledger = yaml.safe_load(fh)
    split_name = BOUND_SPLIT[workload]
    split = ledger["splits"][split_name]
    expected_ids = set(split["ids"])
    name = split["realized_by"][0]
    st = next((s for s in ledger["streams"] if s.get("name") == name), None)
    if st is None:
        raise ValueError("ledger %s 无 realized_by 流 %s" % (workload, name))
    resolved = st.get("resolved") or os.path.expanduser(st["dir"])
    s = stream_mod.load_file_stream(resolved)
    actual_ids = {f["scene_id"] for f in s["frames"]}
    rehash = stream_mod.stream_hash(s["frames"])
    if actual_ids != expected_ids:
        raise ValueError("%s/%s 子流 scene 与 ledger.ids 不符（missing=%d extra=%d）"
                         % (workload, split_name, len(expected_ids - actual_ids),
                            len(actual_ids - expected_ids)))
    if rehash != st.get("sha256"):
        raise ValueError("%s/%s 子流内容 hash 与 ledger 声明不符" % (workload, split_name))
    return {"name": name, "dir": resolved, "sha256": rehash, "n_frames": len(s["frames"]),
            "split": split_name, "ids": sorted(expected_ids)}


def materialize_run(repo_root, order_entry, matrix, split_info,
                    precomputed_validation_cache=None):
    """把一个 order 条目物化为完整 run manifest（纯函数：不写盘）。返回物化记录 dict。"""
    cell_id = order_entry["cell_id"]
    reg = CELL_REGISTRY.get(cell_id)
    if reg is None:
        raise ValueError("未知 cell（不在 CELL_REGISTRY）: %s" % cell_id)
    for field in ("execution_mode", "backend", "scale"):
        if order_entry.get(field) != reg[field]:
            raise ValueError("cell %s 的 %s 不匹配 registry：order=%r registry=%r"
                             % (cell_id, field, order_entry.get(field), reg[field]))

    with open(os.path.join(repo_root, reg["base_manifest"]), encoding="utf-8") as fh:
        m = yaml.safe_load(fh)

    arrival = {k: v for k, v in order_entry["arrival"].items() if k != "tag"}
    m["stream"] = {"kind": "file", "stream_dir": split_info["dir"],
                   "m6_split": {"workload": order_entry["workload"], "split": split_info["split"],
                                "sha256": split_info["sha256"], "n_frames": split_info["n_frames"],
                                "scene_count": len(split_info["ids"])}}
    m["arrival"] = arrival
    m.setdefault("measurement", {})["mode"] = order_entry["mode"]
    m["warmup"] = dict(matrix.get("warmup") or {"mode": "steady", "frames": 8})
    m["seed"] = order_entry.get("repeat_index", 0)
    m["tags"] = [order_entry["run_id"], cell_id, "seq%d" % order_entry["seq"], order_entry["mode"]]
    m.pop("sweep", None)   # D64 #5：删继承的 sweep（单-run provenance 无歧义）

    # D64 #3：vLLM/SGLang 强制覆盖 inputs_dir 到 bound split 的冻结输入，并验证 input provenance
    # 与 bound stream 完全一致（source stream sha + frame count），缺失/不匹配立即失败。
    if order_entry["backend"] in ("vllm", "sglang"):
        _bind_precomputed_inputs(repo_root, m, order_entry["workload"], split_info,
                                 validation_cache=precomputed_validation_cache)

    manifest_mod.validate(m)   # 物化结果必须是合法 manifest，否则立即失败
    return {"run_id": order_entry["run_id"], "seq": order_entry["seq"], "cell_id": cell_id,
            "runtime": reg["runtime"], "launcher": reg["launcher"], "mode": order_entry["mode"],
            "split_sha256": split_info["sha256"], "manifest": m,
            "manifest_sha256": _canonical_sha(m)}


# D64：每 (workload, bound split) 的冻结预计算输入（vLLM/SGLang）。provenance 与 stream 交叉绑定。
PRECOMPUTED_INPUTS = {
    ("impromptu", "test"): {
        "inputs_dir": "~/overdrive_data/streams/impromptu/m6-test_vllm_inputs",
        "provenance": "manifests/m6_impromptu_test_inputs_provenance.json"},
}


def _bind_precomputed_inputs(repo_root, manifest, workload, split_info, validation_cache=None):
    spec = PRECOMPUTED_INPUTS.get((workload, split_info["split"]))
    if spec is None:
        raise ValueError("%s/%s 无冻结预计算输入（vLLM/SGLang 需要）" % (workload, split_info["split"]))
    ppath = os.path.join(repo_root, spec["provenance"])
    if not os.path.isfile(ppath):
        raise ValueError("input provenance 缺失: %s" % spec["provenance"])
    with open(ppath, encoding="utf-8") as fh:
        prov = json.load(fh)
    if prov.get("source_stream_sha256") != split_info["sha256"]:
        raise ValueError("input provenance source_stream_sha256 与 bound stream 不符（%s vs %s）"
                         % (str(prov.get("source_stream_sha256"))[:12], split_info["sha256"][:12]))
    if prov.get("source_frame_count") != split_info["n_frames"]:
        raise ValueError("input provenance frame_count %s != bound stream %s"
                         % (prov.get("source_frame_count"), split_info["n_frames"]))
    # D65：materializer 也重算实际 inputs 目录（不仅信 provenance JSON）。一次
    # materialize_campaign 内相同的冻结 inputs 只扫描一次；下一次物化仍重新扫描。
    from . import launcher as lch
    validation_key = (os.path.abspath(os.path.expanduser(prov.get("output_dir") or "")),
                      _sha256_file(ppath), split_info["sha256"], split_info["n_frames"])
    if validation_cache is None:
        ierr = lch.verify_precomputed_inputs(prov, expected_stream_sha256=split_info["sha256"],
                                             expected_frame_count=split_info["n_frames"])
    else:
        if validation_key not in validation_cache:
            validation_cache[validation_key] = lch.verify_precomputed_inputs(
                prov, expected_stream_sha256=split_info["sha256"],
                expected_frame_count=split_info["n_frames"])
        ierr = validation_cache[validation_key]
    if ierr:
        raise ValueError("实物 precomputed inputs 核验失败: %s" % "; ".join(ierr[:3]))
    manifest.setdefault("adapter_cfg", {})["inputs_dir"] = os.path.expanduser(spec["inputs_dir"])
    manifest["adapter_cfg"]["inputs_provenance_sha256"] = _sha256_file(ppath)


LOCK_PATH = "manifests/m6_readiness_lock.yaml"


def _sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_frozen_inputs(repo_root, order):
    """formal execution 前置：run matrix 必须 frozen:true，且 matrix/order 的真实 SHA 与 readiness
    lock 一致。返回 {matrix_sha, order_sha, lock_sha}；不满足即抛（fail-closed）。"""
    mpath = os.path.join(repo_root, order["generated_from"]["run_matrix_path"])
    with open(mpath, encoding="utf-8") as fh:
        matrix = yaml.safe_load(fh)
    if matrix.get("frozen") is not True:
        raise ValueError("formal 要求 run matrix frozen:true（当前 false 只能 development/dry-run）")
    lock_path = os.path.join(repo_root, LOCK_PATH)
    if not os.path.isfile(lock_path):
        raise ValueError("formal 要求 readiness lock 存在: %s" % LOCK_PATH)
    with open(lock_path, encoding="utf-8") as fh:
        lock = yaml.safe_load(fh)
    matrix_sha = _sha256_file(mpath)
    if lock.get("run_matrix", {}).get("sha256") != matrix_sha:
        raise ValueError("run matrix 真实 SHA 与 lock 不符")
    order_sha = _sha256_file(os.path.join(repo_root, ORDER_PATH))
    if lock.get("order_file", {}).get("sha256") != order_sha:
        raise ValueError("execution order 真实 SHA 与 lock 不符")
    return {"matrix_sha256": matrix_sha, "order_sha256": order_sha, "lock_sha256": _sha256_file(lock_path)}


def materialize_campaign(repo_root, output_dir=None, formal=False):
    """物化整个 order 的全部 schedulable run，赋**全局连续 campaign_seq=0..N-1**（保留原 section +
    section_seq 作 provenance）。``output_dir=None`` = dry-run（零写入）。``formal=True`` 要求冻结输入。"""
    with open(os.path.join(repo_root, ORDER_PATH), encoding="utf-8") as fh:
        order = yaml.safe_load(fh)
    mpath = os.path.join(repo_root, order["generated_from"]["run_matrix_path"])
    with open(mpath, encoding="utf-8") as fh:
        matrix = yaml.safe_load(fh)
    frozen = verify_frozen_inputs(repo_root, order) if formal else None

    split_infos = {wl: bound_split_stream(repo_root, wl) for wl in dl.WORKLOADS}
    precomputed_validation_cache = {}
    records, campaign_seq = [], 0
    for section in ("production_order", "microscope_order"):
        for entry in order.get(section, []):
            rec = materialize_run(repo_root, entry, matrix, split_infos[entry["workload"]],
                                  precomputed_validation_cache=precomputed_validation_cache)
            rec.update({"campaign_seq": campaign_seq, "section": section,
                        "section_seq": entry["seq"]})
            campaign_seq += 1
            records.append(rec)

    runs = [{k: r[k] for k in ("run_id", "campaign_seq", "section", "section_seq", "cell_id",
                               "runtime", "mode", "split_sha256", "manifest_sha256")} for r in records]
    index = {"schema": "m6_campaign_manifest_index_v1", "formal": bool(formal),
             "frozen_inputs": frozen,
             "order_content_sha256": order.get("content_sha256"),
             "run_matrix_sha256": order["generated_from"].get("run_matrix_sha256"),
             "n_runs": len(records), "runs": runs}
    # 全局 campaign_seq 唯一且连续 0..N-1（production+microscope 合并后不冲突）
    seqs = sorted(r["campaign_seq"] for r in runs)
    assert seqs == list(range(len(runs))), "campaign_seq 必须唯一连续"
    index["index_sha256"] = _canonical_sha({k: index[k] for k in
                                            ("formal", "order_content_sha256", "run_matrix_sha256", "runs")})

    if output_dir is None:
        return index, records   # dry-run
    out = os.path.expanduser(output_dir)
    os.makedirs(os.path.join(out, "manifests"), exist_ok=True)
    for r in records:
        with open(os.path.join(out, "manifests", r["run_id"] + ".yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(r["manifest"], fh, allow_unicode=True, sort_keys=False)
    with open(os.path.join(out, "manifest_index.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(index, fh, allow_unicode=True, sort_keys=False)
    # D72/D74：formal campaign 若仓库存在 carry-forward 工件，物化即机械验证并写入 carried receipt（fail-closed）
    if formal and load_carry_forward(repo_root) is not None:
        apply_carry_forward(repo_root, out, index=index,
                            manifests={r["campaign_seq"]: r["manifest"] for r in records})
    return index, records


def materialize_observed_liveness(repo_root, output_dir, stream_dir, decision="D68", max_outstanding=2):
    """物化 D68/D69 的单条 observed-only HF/sat2 supervisor validation campaign。

    此 index 永远 ``formal:false``，但复用同一 ``run_next`` receipt/state-machine；调用方
    必须传 ``shadow=True``，从而由 launcher 机械拒绝任何 prospective test 流。
    """
    sdir = os.path.abspath(os.path.expanduser(stream_dir))
    source = stream_mod.load_file_stream(sdir)
    definition = source.get("split_definition") or {}
    decision = str(decision).upper()
    if decision not in ("D68", "D69"):
        raise ValueError("liveness campaign decision 必须是 D68 或 D69")
    if max_outstanding not in (1, 2):
        raise ValueError("liveness campaign max_outstanding 必须为 1 或 2")
    slug = decision.lower()
    if (source.get("stream_id") != "impromptu/%s-observed-liveness" % slug
            or source.get("purpose") != "%s_observed_only_supervisor_liveness_diagnostic" % slug
            or definition.get("decision") != decision
            or definition.get("source_stream") != "impromptu/mini"
            or "test" not in definition.get("boundary", "").lower()):
        raise ValueError("%s liveness campaign 必须绑定已验证的 observed-only diagnostic stream" % decision)
    digest = stream_mod.stream_hash(source["frames"])
    if digest != source.get("stream_hash"):
        raise ValueError("%s liveness stream 内容 hash 与 stream.yaml 不符" % decision)

    with open(os.path.join(repo_root, "manifests/m1b_impromptu_hf_sweep_dev.yaml"), encoding="utf-8") as fh:
        manifest = yaml.safe_load(fh)
    manifest["stream"] = {
        "kind": "file", "stream_dir": sdir,
        "m6_split": {"workload": "impromptu", "split": "mini",
                     "data_use": "preexisting_observed_exploratory", "sha256": digest,
                     "n_frames": len(source["frames"]),
                     "scene_count": len({f["scene_id"] for f in source["frames"]})},
        "%s_liveness_diagnostic" % slug: {"source_stream_sha256": definition["source_stream_sha256"],
                                     "repetitions": definition["repetitions"]},
    }
    manifest["arrival"] = {"policy": "saturate", "max_outstanding": max_outstanding,
                           "backpressure": "drop_oldest", "cancel_inflight": False}
    manifest["warmup"] = {"frames": 2, "mode": "steady"}
    manifest["measurement"]["mode"] = "production"
    manifest["tags"] = ["%s_observed_liveness_hf_sat%d" % (slug, max_outstanding),
                          "not_formal", "not_test"]
    manifest.pop("sweep", None)
    manifest_mod.validate(manifest)
    record = {"run_id": "%s_impromptu_hf_sat%d_observed_liveness" % (slug, max_outstanding), "campaign_seq": 0,
              "section": "%s_observed_liveness" % slug, "section_seq": 0,
              "cell_id": "impromptu.open_loop_replay.hf.na", "runtime": "impromptu_hf",
              "mode": "production", "split_sha256": digest,
              "manifest_sha256": _canonical_sha(manifest)}
    index = {"schema": "m6_%s_observed_liveness_campaign_v1" % slug, "formal": False,
             "purpose": ("%s full-scale-shaped observed-only liveness/finalize validation; " % decision +
                         "not formal measurement"), "n_runs": 1, "runs": [record],
             "source_stream_sha256": definition["source_stream_sha256"],
             "stream_sha256": digest, "n_frames": len(source["frames"]),
             "max_outstanding": max_outstanding,
             "required_windows_s": {"setup": 900, "stall": 1800}}
    index["index_sha256"] = _canonical_sha({k: index[k] for k in (
        "formal", "purpose", "n_runs", "runs", "source_stream_sha256", "stream_sha256",
        "n_frames", "max_outstanding", "required_windows_s")})
    out = os.path.abspath(os.path.expanduser(output_dir))
    if os.path.exists(out):
        raise ValueError("D68 liveness campaign 输出已存在，拒绝覆盖: %s" % out)
    os.makedirs(os.path.join(out, "manifests"))
    with open(os.path.join(out, "manifests", record["run_id"] + ".yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(manifest, fh, allow_unicode=True, sort_keys=False)
    with open(os.path.join(out, "manifest_index.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(index, fh, allow_unicode=True, sort_keys=False)
    return index


def materialize_d68_liveness(repo_root, output_dir, stream_dir):
    """Compatibility wrapper for D68's frozen evidence builder."""
    return materialize_observed_liveness(repo_root, output_dir, stream_dir, "D68", 2)


# ---- commit 3：receipt / run-next / resume / status ----

# 只有明确的基础设施故障（进入 measurement 前）才允许原位自动重试。任何其它失败一律 hard（停）。
INFRA_FAILURE_CLASSES = frozenset({
    "adapter_start_failure_before_measurement",
    "container_start_failure_before_measurement",
    "ipc_startup_failure",
    "carla_startup_failure",
    "finalizer_signal_terminated_d11",
    "transient_runtime_infrastructure",
})
MAX_ATTEMPTS = 3   # 首次 + 2 次重试


class CampaignLock:
    """campaign 级互斥锁：禁止两个 supervisor 同时驱动同一 campaign。"""

    def __init__(self, campaign_dir):
        self.path = os.path.join(campaign_dir, ".campaign.lock")

    def __enter__(self):
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError("campaign 已被另一 supervisor 锁定: %s（拒绝并发驱动）" % self.path)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        try:
            os.remove(self.path)
        except OSError:
            pass


def _receipts_dir(campaign_dir, create=False):
    d = os.path.join(campaign_dir, "receipts")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def _read_receipts(campaign_dir):
    """只读：receipts 目录不存在则返回 []（不创建）。"""
    d = _receipts_dir(campaign_dir)
    if not os.path.isdir(d):
        return []
    out = []
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            with open(os.path.join(d, fn), encoding="utf-8") as fh:
                out.append(json.load(fh))
    return out


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_receipt(campaign_dir, receipt):
    """每 attempt 独立、不可覆盖；temp 写入 + fsync 后 atomic rename + fsync 目录（崩溃安全）。"""
    d = _receipts_dir(campaign_dir, create=True)
    name = "seq%05d__%s__attempt%d.json" % (receipt["campaign_seq"], receipt["run_id"],
                                            receipt["attempt"])
    final = os.path.join(d, name)
    if os.path.exists(final):
        raise RuntimeError("receipt 已存在，不可覆盖: %s" % name)
    tmp = final + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, final)
    _fsync_dir(d)
    return final


def _index(campaign_dir):
    with open(os.path.join(campaign_dir, "manifest_index.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def campaign_state(campaign_dir):
    """从 receipts 还原每 campaign_seq 的 attempt 列表与终态（只读）。"""
    by_seq = {}
    for r in _read_receipts(campaign_dir):
        by_seq.setdefault(r["campaign_seq"], []).append(r)
    for seq in by_seq:
        by_seq[seq].sort(key=lambda r: r["attempt"])
    return by_seq


def next_action(campaign_dir):
    """按 campaign_seq 顺序决定下一步；run 数量从 manifest_index 推导（不由调用者传）。"""
    n_seqs = _index(campaign_dir)["n_runs"]
    state = campaign_state(campaign_dir)
    for seq in range(n_seqs):
        attempts = state.get(seq, [])
        if any(a["outcome"] == "success" for a in attempts):
            continue                              # 该 seq 已成功，推进
        if any(a["terminal"] and a["outcome"] != "success" for a in attempts):
            return {"action": "stopped", "seq": seq,
                    "reason": "seq %d 已达非成功终态（hard 或第3次 infra），不跳过" % seq}
        if attempts:                              # 最新为非终态 infra_failure → 原位重试
            return {"action": "retry", "seq": seq, "attempt": attempts[-1]["attempt"] + 1}
        return {"action": "run", "seq": seq, "attempt": 1}
    return {"action": "done", "seq": None}


def _run_record_for_seq(index, campaign_seq, campaign_dir):
    run = next((r for r in index["runs"] if r["campaign_seq"] == campaign_seq), None)
    if run is None:
        raise ValueError("manifest_index 无 campaign_seq %d" % campaign_seq)
    run = dict(run)
    run["manifest_path"] = os.path.join(campaign_dir, "manifests", run["run_id"] + ".yaml")
    run["order_content_sha256"] = index.get("order_content_sha256")
    return run


SUCCESS_REQUIRED = ("exit", "sanity", "artifact", "headline_valid", "run_dir", "runtime_identity")


def _is_success(result):
    """success 必须**全部**满足：exit==0、sanity、artifact、headline valid、run_dir、runtime identity。
    仅 {"ok": true} 不算成功。"""
    return (result.get("ok") is True and result.get("exit") == 0
            and result.get("sanity") is True and result.get("artifact") is True
            and result.get("headline_valid") is True and bool(result.get("run_dir"))
            and bool(result.get("runtime_identity")))


def _classify(result, attempt):
    """success / infra_failure / hard_failure + 终态。非 infra 一律 hard（含 ok 但字段不全）。"""
    if _is_success(result):
        return "success", True
    if result.get("failure_class") in INFRA_FAILURE_CLASSES:
        return "infra_failure", attempt >= MAX_ATTEMPTS   # 第3次 infra 也终态（停，不跳过）
    return "hard_failure", True


def _verify_formal_drift(repo_root, index):
    """formal campaign 每次驱动前重验当前**仍冻结**的 matrix/order/lock。"""
    if repo_root is None:
        raise ValueError("formal campaign 驱动须提供 repo_root 以重验冻结输入")
    matrix_path = os.path.join(repo_root, "manifests/m6_run_matrix.yaml")
    with open(matrix_path, encoding="utf-8") as fh:
        matrix = yaml.safe_load(fh) or {}
    if matrix.get("frozen") is not True:
        raise ValueError("formal campaign 当前 matrix 非 frozen:true；已 re-gate，拒绝执行/恢复")
    fi = index.get("frozen_inputs") or {}
    if set(fi) != {"matrix_sha256", "order_sha256", "lock_sha256"}:
        raise ValueError("formal campaign 缺完整 frozen_inputs，拒绝执行/恢复")
    now = {"matrix_sha256": _sha256_file(matrix_path),
           "order_sha256": _sha256_file(os.path.join(repo_root, ORDER_PATH)),
           "lock_sha256": _sha256_file(os.path.join(repo_root, LOCK_PATH))}
    for k, v in now.items():
        if fi.get(k) != v:
            raise ValueError("formal 冻结输入漂移：%s 现=%s 冻结=%s" % (k, v[:12], str(fi.get(k))[:12]))


def run_next(campaign_dir, run_fn, repo_root=None):
    """驱动下一个 campaign_seq（mutex 保护）。run_fn(run_record)->result dict。

    formal campaign：每次驱动前重验 matrix/order/lock 真实 SHA 与 index.frozen_inputs 一致。
    run_fn 抛异常 → 记 hard 失败 receipt（launcher_exception，不归为可重试 infra）。
    """
    with CampaignLock(campaign_dir):
        index = _index(campaign_dir)
        if index.get("formal"):
            _verify_formal_drift(repo_root, index)
        act = next_action(campaign_dir)
        if act["action"] in ("done", "stopped"):
            return act
        # D72：carry-forward 声明了该 seq 却未写入 carried receipt → 拒绝 fresh 重跑（防重复消费 test）
        if act["action"] == "run" and index.get("formal") and repo_root is not None:
            if act["seq"] in _carried_seqs(load_carry_forward(repo_root)):
                raise ValueError("D72：seq %d 声明为 carry-forward 但新 campaign 未写入 carried receipt；"
                                 "请先 materialize（自动应用 carry-forward）再驱动，拒绝 fresh 重跑" % act["seq"])
        seq, attempt = act["seq"], act["attempt"]
        record = _run_record_for_seq(index, seq, campaign_dir)

        try:
            result = run_fn(record)
        except Exception as e:  # noqa: BLE001 - launcher 崩溃也必须落 hard 失败 receipt
            result = {"ok": False, "failure_class": "launcher_exception",
                      "exit": None, "error": repr(e), "phase": "launcher",
                      "diagnostics": {"traceback_tail": traceback.format_exc(limit=12)[-4096:]}}
        outcome, terminal = _classify(result, attempt)
        receipt = {
            "run_id": record["run_id"], "campaign_seq": seq, "section": record.get("section"),
            "section_seq": record.get("section_seq"), "attempt": attempt,
            "cell_id": record["cell_id"], "runtime": record["runtime"], "mode": record["mode"],
            "manifest_sha256": record["manifest_sha256"], "split_sha256": record["split_sha256"],
            "order_content_sha256": record.get("order_content_sha256"),
            "outcome": outcome, "terminal": terminal,
            "exit": result.get("exit"), "sanity": result.get("sanity"),
            "artifact": result.get("artifact"), "headline_valid": result.get("headline_valid"),
            "failure_class": result.get("failure_class"), "error": result.get("error"),
            "run_dir": result.get("run_dir"), "runtime_identity": result.get("runtime_identity"),
            "primary_failure_class": result.get("primary_failure_class"),
            "cleanup_status": result.get("cleanup_status"), "ipc_root": result.get("ipc_root"),
            "timeout_policy": result.get("timeout_policy"),
            "phase": result.get("phase"), "diagnostics": result.get("diagnostics"),
        }
        _write_receipt(campaign_dir, receipt)
        return {"action": "ran", "seq": seq, "attempt": attempt, "outcome": outcome,
                "terminal": terminal}


def status(campaign_dir):
    """只读汇总：进度 + 每 seq 的 attempt 终态（**不创建任何目录/文件**）。"""
    n_seqs = _index(campaign_dir)["n_runs"]
    state = campaign_state(campaign_dir)
    succ = {s: [a for a in atts if a["outcome"] == "success"] for s, atts in state.items()}
    done = sum(1 for atts in succ.values() if atts)
    carried = sum(1 for atts in succ.values() if any(a.get("carried_forward") for a in atts))
    stopped = [s for s, a in state.items()
               if any(x["terminal"] and x["outcome"] != "success" for x in a)]
    return {"n_seqs": n_seqs, "done": done,
            "carried_forward": carried, "executed_current_epoch": done - carried,
            "stopped_seqs": sorted(stopped),
            "next": next_action(campaign_dir),
            "attempts": {s: [a["outcome"] for a in state[s]] for s in sorted(state)}}


# ---- D77：显式单用途 finalize recovery ----
# 外部 harness 在 finalize 阶段杀掉一次【测量已完整】的 run（_base_summary 已落盘、无 run_summary、无 receipt）。
# 现存事件日志足以完成 finalize（avh.finalize 只读已写 events、不接触 GPU/模型/stream）→ 同一次测量的可重入收尾。
# **刻意做成独立命令而非 run-next 自动接管**：把"可安全 salvage 的完整测量"与"尚未 receipt 的一般 orphan"分开，
# 不削弱 held-out test 的防重消费边界。任一资格不符即 fail-closed；不消费 test/GPU。

_CORE_LOG_RE = re.compile(r"events\.(core|adapter)\.(\d+)\.jsonl$")


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True   # 存在但非本用户
    return True


def _default_finalize_runner(repo_root, runtime, run_dir, base_path):
    """在 runtime 自身 Python 内跑既有 ``avh.finalize <run_dir> <base_path>``（D73 闭包保证可 finalize）。"""
    import subprocess
    from . import preflight as pf
    py = pf.RUNTIME_SPECS[runtime]["python"]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(os.path.join(repo_root, "harness/core")),
                                         os.path.abspath(repo_root)])
    return subprocess.run([py, "-m", "avh.finalize", run_dir, base_path], env=env).returncode


def recover_finalize(campaign_dir, orphan_run_dir, repo_root, finalize_runner=None):
    """把一个【测量已完整、finalize 被外部中断】的 orphan run 收尾并作为当前 seq 的正式结果写入。

    fail-closed 资格（任一不符即抛）：campaign 停在某 seq 且该 seq 无 receipt；orphan 存在且有 _base_summary；
    _base_summary 记 adapter_returncode==0、counts scheduled==offered==admitted==outputs==N>0、
    dropped==cancelled==errors==0；orphan manifest 的 canonical SHA == campaign seq 记录 manifest_sha256，
    split==、canonical run_id 匹配；事件档相关 pid 无活进程。

    可重入：run_summary 已存在则跳过 finalize、直接验证；receipt 已存在则拒绝（已终态）。不消费 test/GPU。
    minted receipt 标 ``recovered_finalize=true`` + 原始 core/adapter/base SHA + recovery 时间 + finalizer identity。"""
    from . import launcher as lch
    orphan = os.path.abspath(os.path.expanduser(orphan_run_dir))
    index = _index(campaign_dir)
    act = next_action(campaign_dir)
    if act.get("action") not in ("run", "stopped"):
        raise ValueError("D77 recover-finalize：campaign next=%s，非 run/stopped 停点" % act.get("action"))
    seq = act["seq"]
    if campaign_state(campaign_dir).get(seq):
        raise ValueError("D77：seq %d 已有 receipt，拒绝 recover（已终态）" % seq)
    rec = _run_record_for_seq(index, seq, campaign_dir)
    if not os.path.isdir(orphan):
        raise ValueError("D77：orphan run dir 不存在: %s" % orphan)
    base_path = os.path.join(orphan, "_base_summary.json")
    if not os.path.isfile(base_path):
        raise ValueError("D77：orphan 缺 _base_summary.json（测量未完成，不可 recover）")
    with open(base_path, encoding="utf-8") as fh:
        base = json.load(fh)
    counts = base.get("counts") or {}
    if base.get("adapter_returncode") != 0:
        raise ValueError("D77：adapter_returncode=%s != 0，不可 recover" % base.get("adapter_returncode"))
    n = counts.get("scheduled")
    if not n or not (counts.get("offered") == counts.get("admitted") == counts.get("outputs") == n):
        raise ValueError("D77：counts 非 scheduled==offered==admitted==outputs（测量不完整）: %s" % counts)
    if counts.get("dropped") or counts.get("cancelled") or counts.get("errors"):
        raise ValueError("D77：dropped/cancelled/errors 非 0，不可 recover: %s" % counts)
    with open(os.path.join(orphan, "manifest.yaml"), encoding="utf-8") as fh:
        omani = yaml.safe_load(fh)
    if _canonical_sha(omani) != rec["manifest_sha256"]:
        raise ValueError("D77：orphan manifest canonical SHA 与 campaign seq %d 记录不符" % seq)
    if ((omani.get("stream") or {}).get("m6_split") or {}).get("sha256") != rec["split_sha256"]:
        raise ValueError("D77：orphan split SHA 与 campaign seq %d 记录不符" % seq)
    if not str(base.get("run_id", "")).endswith(rec["run_id"]):
        raise ValueError("D77：orphan run_id 与 canonical %s 不符" % rec["run_id"])
    core_logs, event_shas = [], {}
    for fn in sorted(os.listdir(orphan)):
        m = _CORE_LOG_RE.match(fn)
        if m:
            if _pid_alive(int(m.group(2))):
                raise ValueError("D77：事件档相关进程 pid %s 仍活，拒绝 recover" % m.group(2))
            p = os.path.join(orphan, fn)
            event_shas[fn] = _sha256_file(p)
            if m.group(1) == "core":
                core_logs.append(p)
    if not core_logs:
        raise ValueError("D77：orphan 无 core 事件日志，无法 finalize")
    # ---- 资格通过 → finalize（可重入：已有 run_summary 则跳过）----
    ident = lch._runtime_identity(rec["runtime"])
    summary_path = os.path.join(orphan, "run_summary.json")
    if not os.path.isfile(summary_path):
        rc = (finalize_runner or _default_finalize_runner)(repo_root, rec["runtime"], orphan, base_path)
        if rc != 0 or not os.path.isfile(summary_path):
            raise RuntimeError("D77：avh.finalize 失败 rc=%s（可重入重试，不消费 test）" % rc)
    result = lch.result_from_run_summary(orphan, ident)
    if not result.get("ok"):
        raise RuntimeError("D77：recovered run_summary 无效（headline/artifact/event_loss）：%s"
                           % result.get("failure_class"))
    receipt = {
        "run_id": rec["run_id"], "campaign_seq": seq, "attempt": 1,
        "section": rec.get("section"), "section_seq": rec.get("section_seq"),
        "cell_id": rec["cell_id"], "runtime": rec["runtime"], "mode": rec.get("mode"),
        "manifest_sha256": rec["manifest_sha256"], "split_sha256": rec["split_sha256"],
        "order_content_sha256": index.get("order_content_sha256"),
        "outcome": "success", "terminal": True, "recovered_finalize": True,
        "exit": 0, "sanity": result.get("sanity"), "artifact": result.get("artifact"),
        "headline_valid": result.get("headline_valid"), "failure_class": None, "error": None,
        "run_dir": orphan, "runtime_identity": ident,
        "recovery_provenance": {
            "decision": "D77",
            "recovered_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
            "finalizer_identity": ident,
            "base_summary_sha256": _sha256_file(base_path),
            "event_log_sha256": event_shas,
            "note": "同一次测量的 finalize 收尾；avh.finalize 只读已写 events，不接触 GPU/模型/stream，未消费 test"},
    }
    _write_receipt(campaign_dir, receipt)
    return {"action": "recovered", "seq": seq, "outcome": "success", "terminal": True,
            "recovered_finalize": True, "run_dir": orphan}


# ---- D72：seq 0 跨冻结 carry-forward 合约 ----
# D71 唯一运行时修复在 core driver → 须全新 A/B freeze；但 seq 0 已是有效正式测量，不得重复消费 test，
# 也不得靠复制 receipt 绕过 provenance。本合约只允许机械继承 seq 0 这一个 run，任一绑定不符即 fail-closed。

CARRY_FORWARD_PATH = "manifests/m6_carry_forward.yaml"


def _git_commit_exists(repo_root, sha):
    import subprocess
    if not sha:
        return False
    try:
        r = subprocess.run(["git", "-C", str(repo_root), "cat-file", "-e", "%s^{commit}" % sha],
                           capture_output=True, timeout=15)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _git_changed_files(repo_root, base, head="HEAD"):
    """``git diff --name-only base..head`` 的文件列表（等价证明用）。"""
    import subprocess
    r = subprocess.run(["git", "-C", str(repo_root), "diff", "--name-only", "%s..%s" % (base, head)],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise ValueError("git diff %s..%s 失败: %s" % (base, head, r.stderr.strip()))
    return [l.strip() for l in r.stdout.splitlines() if l.strip()]


def _git_is_ancestor(repo_root, base, head="HEAD"):
    """Return whether ``base`` is an ancestor of ``head`` (attested code must remain in lineage)."""
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(repo_root), "merge-base", "--is-ancestor", base, head],
                           capture_output=True, timeout=15)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _run_path_violations(changed, globs):
    """changed 中命中任一 run-path glob（目录以 / 结尾按前缀）的文件。"""
    hit = []
    for f in changed:
        if any(f == g or (g.endswith("/") and f.startswith(g)) for g in globs):
            hit.append(f)
    return hit


# D78/D79：finalize computation 文件（从 events 算 summary，非 measurement）。它们改动不影响【已 finalize 且
# run_summary SHA 已 pin】的 carried run 的存档结果——除非改动会改变输出。故这些文件在 epoch..HEAD 若有改动，
# 必须由 carry-forward 工件的 finalize_output_equivalence 证据（old==new 逐字节）机械背书，否则 fail-closed。
FINALIZE_COMPUTATION_FILES = frozenset({
    "harness/core/avh/finalize.py", "harness/core/avh/aggregate.py",
    "harness/core/avh/metrics.py", "harness/core/avh/movement.py",
    "harness/core/avh/eventio.py",
})


def _check_finalize_equivalence(repo_root, art, changed):
    """D78：epoch..HEAD 触及的 finalize computation 文件必须被 finalize_output_equivalence 背书。"""
    fin_changed = sorted(f for f in changed if f in FINALIZE_COMPUTATION_FILES)
    if not fin_changed:
        return
    fe = art.get("finalize_output_equivalence")
    if not isinstance(fe, dict):
        raise ValueError("carry-forward：finalize 计算文件在 epoch..HEAD 被改（%s）但工件缺 "
                         "finalize_output_equivalence 背书" % fin_changed)
    declared = set(fe.get("changed_files") or [])
    missing = [f for f in fin_changed if f not in declared]
    if missing:
        raise ValueError("carry-forward：finalize 变更文件未被 finalize_output_equivalence 声明: %s" % missing)
    decl = fe.get("evidence") or {}
    p = os.path.join(str(repo_root), decl.get("path", ""))
    if not decl.get("path") or not os.path.isfile(p) or _sha256_file(p) != decl.get("sha256"):
        raise ValueError("carry-forward：finalize_output_equivalence 证据缺失或 SHA 不符")
    ev = _load_json_file(p)
    if not (ev.get("schema") == "m6_finalize_output_equivalence_v1"
            and (ev.get("result") or {}).get("byte_identical") is True):
        raise ValueError("carry-forward：finalize_output_equivalence 证据未证 byte_identical")


def _load_json_file(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_carry_forward(repo_root, path=None):
    p = os.path.join(str(repo_root), path or CARRY_FORWARD_PATH)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _carried_seqs(artifact):
    return [e.get("campaign_seq") for e in ((artifact or {}).get("carried") or [])]


CARRY_FORWARD_SCHEMA = "m6_carry_forward_v7"
CARRY_FORWARD_SEQS = list(range(142))   # D81：严格 {seq0..141}


def verify_carry_forward(repo_root, index, artifact=None, diff_probe=None, manifests=None):
    """机械验证 carry-forward 工件（v7，严格 {seq0..141}）对**新** campaign index 成立，返回待写入的
    carried receipt 列表。任一不符即抛（fail-closed）；minted receipt 由本函数据验证证据**现造**（非复制）。

    每 seq 验证：新 index record 的 run_id/cell/runtime/manifest/split ↔ 工件；epoch_frozen_commit 与顶层
    一致且在仓库历史；run_git_sha 在仓库历史且绑定 runtime_identity；旧 receipt/run_summary 文件+SHA+字段。
    **等价证明 = post_measurement_profiler_protocol_only**：D81 attestation 机械证明 ``run.py`` 从文件开头
    至唯一 ``summary = driver.run()`` 锚点的 old/new bytes 完全相同；除 ``run.py`` 外测量 run-path 零变化；
    profiler helper/policy 明确绑定。attested code commit 必须是当前 HEAD 的祖先，且其后不得再出现任何
    测量 run-path 变更。"""
    art = artifact if artifact is not None else load_carry_forward(repo_root)
    if art is None:
        return []
    if art.get("schema") != CARRY_FORWARD_SCHEMA:
        raise ValueError("carry-forward 工件 schema 非 %s" % CARRY_FORWARD_SCHEMA)
    allowed = art.get("allowed_seqs")
    if allowed != CARRY_FORWARD_SEQS or _carried_seqs(art) != CARRY_FORWARD_SEQS:
        raise ValueError("carry-forward v7 只允许严格 {seq0..141}（allowed=%s carried=%s）"
                         % (allowed, _carried_seqs(art)))
    epoch = art.get("superseded_epoch_commit")
    if not _git_commit_exists(repo_root, epoch):
        raise ValueError("carry-forward superseded_epoch_commit 不在仓库历史: %s" % epoch)
    probe = diff_probe or _git_changed_files
    changed = probe(repo_root, epoch)
    # D78：finalize computation 文件若在 epoch..HEAD 被改，须由 finalize_output_equivalence 背书（否则 fail-closed）
    _check_finalize_equivalence(repo_root, art, changed)
    att = art.get("measurement_path_invariance_attestation")
    if not isinstance(att, dict):
        raise ValueError("carry-forward v7 缺 measurement_path_invariance_attestation")
    attested_head = att.get("head_commit")
    if not _git_commit_exists(repo_root, attested_head):
        raise ValueError("carry-forward attested head_commit 不在仓库历史: %s" % attested_head)
    if not _git_is_ancestor(repo_root, attested_head):
        raise ValueError("carry-forward attested head_commit 不是当前 HEAD 祖先")
    changed_to_attested = probe(repo_root, epoch, attested_head)
    changed_after_attested = probe(repo_root, attested_head)
    attestation_cache = {}
    minted = []
    for e in art["carried"]:
        seq = e["campaign_seq"]
        rec = next((r for r in index["runs"] if r["campaign_seq"] == seq), None)
        if rec is None:
            raise ValueError("新 index 无 campaign_seq %d" % seq)
        # 1) 新 index seq record ↔ 工件逐字段（同一 manifest/split/cell/runtime）
        for k in ("run_id", "cell_id", "runtime", "manifest_sha256", "split_sha256"):
            want = e["canonical_run_id"] if k == "run_id" else e.get(k)
            if rec.get(k) != want:
                raise ValueError("carry-forward seq%d 新 index %s 不符：新=%s 工件=%s"
                                 % (seq, k, rec.get(k), want))
        # 2) epoch 一致；测量身份绑定：conda→run_git_sha（git:，在仓库历史）；container→run_image_sha（img:，= pinned image）
        if e.get("epoch_frozen_commit") != epoch:
            raise ValueError("carry-forward seq%d epoch_frozen_commit 与顶层不一致" % seq)
        rid_str = str(e.get("runtime_identity", ""))
        if rec["runtime"] == "minddrive_container":
            ris = e.get("run_image_sha") or ""
            if ("img:%s" % ris[:16]) not in rid_str:
                raise ValueError("carry-forward seq%d container runtime_identity 未绑定 run_image_sha" % seq)
            from . import preflight as pf
            pinned = ((pf.RUNTIME_SPECS.get("minddrive_container") or {}).get("container_image_id") or "")[7:23]
            if not pinned or ris[:16] != pinned:
                raise ValueError("carry-forward seq%d run_image_sha 与 pinned image 不符" % seq)
            bind = {"run_image_sha": ris}
        else:
            rgs = e.get("run_git_sha")
            if not _git_commit_exists(repo_root, rgs):
                raise ValueError("carry-forward seq%d run_git_sha 不在仓库历史: %s" % (seq, rgs))
            if ("git:%s" % rgs[:8]) not in rid_str:
                raise ValueError("carry-forward seq%d runtime_identity 未绑定 run_git_sha" % seq)
            bind = {"run_git_sha": rgs}
        # 3) 旧 receipt：文件存在 + SHA + 关键字段（含 outcome=success，落实"来源 receipt 均有效 success"）
        rc_decl = e["source_receipt"]
        if not os.path.isfile(rc_decl["path"]) or _sha256_file(rc_decl["path"]) != rc_decl["sha256"]:
            raise ValueError("carry-forward seq%d 旧 receipt 缺失或 SHA 不符: %s" % (seq, rc_decl["path"]))
        with open(rc_decl["path"], encoding="utf-8") as fh:
            old = json.load(fh)
        expect = {"campaign_seq": seq, "run_id": e["canonical_run_id"], "outcome": "success",
                  "terminal": True, "headline_valid": True, "manifest_sha256": e["manifest_sha256"],
                  "split_sha256": e["split_sha256"], "runtime_identity": e["runtime_identity"]}
        for k, v in expect.items():
            if old.get(k) != v:
                raise ValueError("carry-forward seq%d 旧 receipt 字段 %s 不符：receipt=%s 工件=%s"
                                 % (seq, k, old.get(k), v))
        # 4) 旧 run_summary：文件存在 + SHA
        rs_decl = e["source_run_summary"]
        if not os.path.isfile(rs_decl["path"]) or _sha256_file(rs_decl["path"]) != rs_decl["sha256"]:
            raise ValueError("carry-forward seq%d 旧 run_summary 缺失或 SHA 不符: %s" % (seq, rs_decl["path"]))
        # 5) 等价证明：D81 post-measurement-only attestation
        eq = e.get("equivalence") or {}
        if eq.get("kind") != "post_measurement_profiler_protocol_only":
            raise ValueError("carry-forward seq%d 等价证明 kind 须 post_measurement_profiler_protocol_only" % seq)
        globs = eq.get("run_path_globs") or []
        if not globs:
            raise ValueError("carry-forward seq%d 缺 equivalence.run_path_globs" % seq)
        cache_key = tuple(globs)
        if cache_key not in attestation_cache:
            from .attestation import verify_measurement_path_invariance
            attestation_cache[cache_key] = verify_measurement_path_invariance(
                repo_root, epoch, attested_head, changed_to_attested, globs, att)
        post_hit = _run_path_violations(changed_after_attested, globs)
        if post_hit:
            raise ValueError("carry-forward seq%d attested commit 后测量 run-path 被改：%s" % (seq, post_hit))
        attested = attestation_cache[cache_key]
        # ---- 全通过：现造 carried receipt（含验证证据，非复制旧 receipt）----
        minted.append({
            "run_id": e["canonical_run_id"], "campaign_seq": seq, "attempt": 1,
            "section": rec.get("section"), "section_seq": rec.get("section_seq"),
            "cell_id": rec["cell_id"], "runtime": rec["runtime"], "mode": rec.get("mode"),
            "manifest_sha256": e["manifest_sha256"], "split_sha256": e["split_sha256"],
            "order_content_sha256": index.get("order_content_sha256"),
            "outcome": "success", "terminal": True, "carried_forward": True,
            "exit": 0, "sanity": True, "artifact": True, "headline_valid": True,
            "failure_class": None, "error": None,
            "run_dir": old.get("run_dir"), "runtime_identity": e["runtime_identity"],
            "carry_forward_provenance": {
                "decision": "D81", "superseded_epoch_commit": epoch, **bind,
                "source_receipt_sha256": rc_decl["sha256"],
                "source_run_summary_sha256": rs_decl["sha256"],
                "equivalence_kind": "post_measurement_profiler_protocol_only",
                "equivalence_verified": True, "attested_head_commit": attested_head,
                "attested_prefix_sha256": attested["prefix_sha256"],
                "profiler_policy_sha256": attested["profiler_policy_sha256"],
                "run_path_globs": globs},
        })
    return minted


def apply_carry_forward(repo_root, campaign_dir, index=None, artifact=None, diff_probe=None, manifests=None):
    """机械验证 carry-forward 工件并把 carried receipt 写入新 campaign 的 receipts/（fail-closed）。
    返回写入条数。``_write_receipt`` 不可覆盖 → fresh campaign 无既有 seq0..16 receipt。"""
    idx = index if index is not None else _index(campaign_dir)
    minted = verify_carry_forward(repo_root, idx, artifact=artifact, diff_probe=diff_probe, manifests=manifests)
    for r in minted:
        _write_receipt(campaign_dir, r)
    return len(minted)
