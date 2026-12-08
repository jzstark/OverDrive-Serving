"""M6 campaign preflight（D61 ③ commit 4）：runtime env 快照 + GPU/磁盘 preflight **verify 路径**。

**只验证、不改 GPU 状态**：逐 runtime 采身份（executable / pip-freeze SHA / torch·CUDA / 容器 digest），
真实读取 nvidia-smi 的 persistence 与 graphics clock（**不写**），核验磁盘余量。GPU 锁频/persistence 的
实际施加由用户显式执行（`sudo nvidia-smi -pm 1` / `-lgc 2400`），本模块只在其后核验并把实证写入 snapshot。
"""

import hashlib
import os
import shutil
import subprocess

FROZEN_DISK_BUDGET_GB = 659   # D3
REQUIRED_GRAPHICS_CLOCK_MHZ = 2400   # M0b S4
GPU_LOCK_COMMANDS = ["sudo nvidia-smi -pm 1", "sudo nvidia-smi -lgc %d" % REQUIRED_GRAPHICS_CLOCK_MHZ]

# 每 runtime 的身份规格。conda=本机 env python；container=docker 镜像（digest 待用户 pin）。
RUNTIME_SPECS = {
    "impromptu_hf": {"kind": "conda", "python": "/home/stark/Tools/anaconda3/envs/impromptu/bin/python"},
    "impromptu_vllm": {"kind": "conda", "python": "/home/stark/Tools/anaconda3/envs/impromptu-vllm/bin/python"},
    "impromptu_sglang": {"kind": "conda", "python": "/home/stark/Tools/anaconda3/envs/impromptu-golden/bin/python"},
    "simlingo": {"kind": "conda", "python": "/home/stark/Tools/anaconda3/envs/simlingo/bin/python"},
    "safeauto": {"kind": "conda", "python": "/home/stark/Tools/anaconda3/envs/safeauto/bin/python"},
    # 按**不可变 local image ID** pin（非可变 tag），并 fail-closed 校验 provenance labels。
    "minddrive_container": {
        "kind": "container",
        "container_image_id": "sha256:6c866ab6ea02c98f554c000ae03eed524a4e0ed242e1fe5197eedc92b098dce6",
        "lookup_tag": "overdrive-minddrive-measurement:0736b4f-d66-gpu",
        "required_labels": {
            "org.overdrive.overdrive_commit": "0736b4f86683988c719c8181b216c55464009f27",
            "org.overdrive.minddrive_commit": "1a4085dab1c20895a0c8d2b67b4f8e65712fa8de",
            "org.overdrive.carla_agents_tree_sha256":
                "39402c5ba537750318d35c576612e752c08110e2f3a948ea69a4b780faa96bef",
            "org.overdrive.gpu_extension_bootstrap": "clean_docker_run_gpus_all",
        },
    },
}


def _run(cmd, timeout=60, env=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False, env=env)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return None, "", repr(e)


def _clean_env():
    """去掉 PYTHONPATH（否则 env python 的 pip freeze 会被 repo-local editable 污染，指纹不稳）。"""
    e = dict(os.environ)
    e.pop("PYTHONPATH", None)
    return e


def _normalize_pip_freeze(text):
    """规范化：剔除不稳定的 repo-local editable / PYTHONPATH 注入行；项目代码身份另用 Git SHA 绑定。"""
    keep = []
    for line in text.splitlines():
        low = line.strip().lower()
        if low.startswith("-e ") or "overdrive" in low or "avh_sdk" in low or line.strip().startswith("avh=="):
            continue
        keep.append(line.strip())
    return "\n".join(sorted(keep))


def _git_sha(repo_root="."):
    rc, out, _ = _run(["git", "-C", repo_root, "rev-parse", "HEAD"])
    return out if rc == 0 else None


def runtime_snapshot(runtime_id, spec=None):
    """采一个 runtime 的身份（不跑模型）。返回 {available, ...identity}。"""
    spec = spec or RUNTIME_SPECS[runtime_id]
    snap = {"runtime": runtime_id, "kind": spec["kind"]}
    if spec["kind"] == "conda":
        py = spec["python"]
        snap["python"] = py
        if not os.path.isfile(py):
            return {**snap, "available": False, "reason": "python 不存在"}
        clean = _clean_env()
        rc, ver, _ = _run([py, "-c", "import sys;print(sys.version.split()[0])"], env=clean)
        rc2, freeze, _ = _run([py, "-m", "pip", "freeze"], env=clean)
        rc3, tc, _ = _run([py, "-c", "import torch;print(torch.__version__, torch.version.cuda)"], env=clean)
        norm = _normalize_pip_freeze(freeze) if rc2 == 0 else ""
        snap.update({
            "available": rc == 0 and rc2 == 0,
            "python_version": ver if rc == 0 else None,
            # 规范化后指纹（剔除 repo-local editable/PYTHONPATH 注入，PYTHONPATH 已从子进程去除）
            "pip_freeze_sha256": hashlib.sha256(norm.encode()).hexdigest() if rc2 == 0 else None,
            "pip_freeze_lines": len(norm.splitlines()) if rc2 == 0 else None,
            "repo_code_git_sha": _git_sha(),   # 项目代码身份用 Git SHA，不进 pip 指纹
            "torch_cuda": tc if rc3 == 0 else None,
        })
        return snap
    # container：按不可变 image ID inspect，fail-closed 校验 Id 与 provenance labels。
    image_id = spec.get("container_image_id")
    if not image_id:
        return {**snap, "available": False, "container_image_id": None,
                "reason": "container image ID 未 pin（gap：formal 前须 pin GPU-final 镜像）"}
    snap["container_image_id"] = image_id
    snap["lookup_tag"] = spec.get("lookup_tag")
    rc, out, err = _run(["docker", "image", "inspect", "--format",
                         "{{.Id}}\t{{json .Config.Labels}}", image_id])
    if rc != 0:
        return {**snap, "available": False, "reason": "docker inspect 失败: %s" % (err or out)}
    id_line, _, labels_json = out.partition("\t")
    if id_line.strip() != image_id:
        return {**snap, "available": False, "reason": "image Id 与 pin 不符: %s" % id_line}
    try:
        import json as _json
        labels = _json.loads(labels_json) or {}
    except ValueError:
        return {**snap, "available": False, "reason": "labels 不可解析"}
    bad = {k: labels.get(k) for k, v in spec["required_labels"].items() if labels.get(k) != v}
    if bad:
        return {**snap, "available": False, "reason": "provenance label 不符: %s" % bad}
    return {**snap, "available": True, "labels_verified": list(spec["required_labels"])}


def parse_gpu_status(persistence_raw, clock_raw):
    """解析 nvidia-smi 的 persistence_mode 与 clocks.applications.graphics。"""
    persistence = (persistence_raw or "").strip().lower() == "enabled"
    mhz = None
    for tok in (clock_raw or "").split():
        if tok.isdigit():
            mhz = int(tok)
            break
    locked = persistence and mhz == REQUIRED_GRAPHICS_CLOCK_MHZ
    return {"persistence_enabled": persistence, "graphics_clock_mhz": mhz,
            "required_clock_mhz": REQUIRED_GRAPHICS_CLOCK_MHZ, "locked": locked,
            "raw": {"persistence": persistence_raw, "clock": clock_raw}}


def gpu_status():
    """真实读取 nvidia-smi（**不写 GPU**）。用 clocks.current.graphics（applications.graphics 在
    4090/新驱动上已 deprecated）；`-lgc 2400` 会把 current graphics clock 钉在 2400。"""
    rc, out, err = _run(["nvidia-smi",
                         "--query-gpu=persistence_mode,clocks.current.graphics",
                         "--format=csv,noheader"])
    if rc != 0 or not out:
        return {"persistence_enabled": False, "graphics_clock_mhz": None, "locked": False,
                "error": err or "nvidia-smi 不可用"}
    persistence_raw, _, clock_raw = out.partition(",")
    return parse_gpu_status(persistence_raw, clock_raw)


def disk_status(repo_root="."):
    """磁盘现状。**preliminary**：此处仅 free_gb>0；最终 formal gate 须
    free_gb >= estimated_campaign_peak_gb + safety_margin（D61 步骤⑤，shadow smoke 后估峰值）。"""
    usage = shutil.disk_usage(os.path.expanduser(repo_root))
    free_gb = round(usage.free / 1e9)
    return {"budget_gb": FROZEN_DISK_BUDGET_GB, "decision": "D3",
            "filesystem_total_gb": round(usage.total / 1e9), "free_gb": free_gb,
            "ok": free_gb > 0, "gate": "preliminary_free_gt_0",
            "final_gate": "free_gb >= estimated_campaign_peak_gb + safety_margin_gb (D61 step 5)"}


def final_disk_gate(free_gb, estimated_campaign_peak_gb, safety_margin_gb):
    """D61 步骤⑤最终磁盘 gate（campaign_peak_headroom_v1）：free_gb 须 ≥ 峰值 + margin。
    最终 readiness 必须**拒绝** preliminary_free_gt_0，只接受本 gate。"""
    need = estimated_campaign_peak_gb + safety_margin_gb
    return {"gate": "campaign_peak_headroom_v1", "free_gb": free_gb,
            "estimated_campaign_peak_gb": estimated_campaign_peak_gb,
            "safety_margin_gb": safety_margin_gb, "required_free_gb": need,
            "ok": free_gb >= need}


def is_final_disk_gate(disk):
    """最终 formal gate 只接受 campaign_peak_headroom_v1（拒绝 preliminary_free_gt_0）。"""
    return isinstance(disk, dict) and disk.get("gate") == "campaign_peak_headroom_v1" and disk.get("ok") is True


# D73：正式 run+finalize 闭包探针。finalize 在 runtime 自身 Python 内跑（run.py 用 sys.executable），
# 故每个 runtime 必须能 import 全 run/finalize 链并做 Parquet 读写 + pandas 转换。**不得**再用
# `avh.cli --help`（lazy import）代替——那正是漏掉 SafeAuto/vLLM 缺 pyarrow/pandas 的原因（D73）。
_CLOSURE_SNIPPET = (
    "import avh.run, avh.stream, avh.aggregate, avh.metrics, avh.finalize, avh.movement\n"
    "import pyarrow as pa, pyarrow.parquet as pq, pandas as pd, tempfile, os\n"
    "d=tempfile.mkdtemp()\n"
    "ep=os.path.join(d,'events.parquet'); pq.write_table(pa.table({'event_type':['frame_lifecycle'],'t_start_ns':[1]}), ep)\n"
    "tt=pq.read_table(ep); assert tt.num_rows==1\n"
    "df=tt.to_pandas(); assert len(df)==1\n"
    "mp=os.path.join(d,'manifest.parquet'); pq.write_table(pa.table({'frame_id':['f0'],'scene_id':['s0']}), mp)\n"
    "assert pq.read_table(mp).num_rows==1\n"
    "print('CLOSURE_OK')\n"
)


def runtime_closure_probe(repo_root, runtime_id, spec=None):
    """在 runtime 自身 Python（container 在冻结镜像内）实跑 run+finalize import 闭包 +
    file-stream/events Parquet 读写 + pandas 转换。fail-closed：任一失败 ok=False。"""
    spec = spec or RUNTIME_SPECS[runtime_id]
    kind = spec.get("kind")
    if kind == "conda":
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(os.path.join(repo_root, "harness/core")),
                                             os.path.abspath(repo_root)])
        rc, out, err = _run([spec["python"], "-c", _CLOSURE_SNIPPET], timeout=180, env=env)
    elif kind == "container":
        image = spec.get("container_image_id")
        if not image:
            return {"runtime": runtime_id, "ok": False, "detail": "container image 未 pin"}
        rc, out, err = _run(["docker", "run", "--rm", "--entrypoint",
                             "/opt/conda/envs/avh/bin/python", image, "-c", _CLOSURE_SNIPPET],
                            timeout=300)
    else:
        return {"runtime": runtime_id, "ok": False, "detail": "unknown kind %r" % kind}
    ok = bool(rc == 0 and "CLOSURE_OK" in (out or ""))
    detail = "run+finalize import + parquet read/write + pandas conversion OK" if ok else \
             ((err or out or "closure failed").strip().splitlines() or ["closure failed"])[-1][:300]
    return {"runtime": runtime_id, "ok": ok, "detail": detail}


def preflight(repo_root="."):
    """组装 preflight 证据 + 整体 pass/fail（verify only）。GPU 未锁 / runtime 缺失 / 闭包失败 / 磁盘不足 → FAIL。"""
    gpu = gpu_status()
    runtimes = {rid: runtime_snapshot(rid) for rid in RUNTIME_SPECS}
    closures = {rid: runtime_closure_probe(repo_root, rid) for rid in RUNTIME_SPECS}
    disk = disk_status(repo_root)
    runtimes_ok = all(r.get("available") for r in runtimes.values())
    closures_ok = all(c.get("ok") for c in closures.values())
    evidence = {"schema": "m6_preflight_v1", "gpu": gpu, "runtimes": runtimes, "closures": closures,
                "disk": disk, "gpu_lock_commands": GPU_LOCK_COMMANDS,
                "overall_pass": bool(gpu["locked"] and runtimes_ok and closures_ok and disk["ok"])}
    return evidence


def final_preflight(repo_root=".", disk_peak_path="manifests/m6_disk_peak_estimate.json"):
    """final preflight（D62）：disk 用**冻结 disk-peak estimate** + 实时 free 生成
    `campaign_peak_headroom_v1`（拒 preliminary）。GPU/runtime 同 verify 路径。"""
    import json
    gpu = gpu_status()
    runtimes = {rid: runtime_snapshot(rid) for rid in RUNTIME_SPECS}
    closures = {rid: runtime_closure_probe(repo_root, rid) for rid in RUNTIME_SPECS}
    runtimes_ok = all(r.get("available") for r in runtimes.values())
    closures_ok = all(c.get("ok") for c in closures.values())
    with open(os.path.join(repo_root, disk_peak_path), encoding="utf-8") as fh:
        peak = json.load(fh)
    free_gb = round(shutil.disk_usage(os.path.expanduser(repo_root)).free / 1e9)
    disk = final_disk_gate(free_gb, peak["estimated_campaign_peak_gb"], peak["safety_margin_gb"])
    disk["decision"] = "D3+D61"
    return {"schema": "m6_preflight_v2", "gpu": gpu, "runtimes": runtimes, "closures": closures,
            "disk": disk, "disk_peak_source": disk_peak_path, "gpu_lock_commands": GPU_LOCK_COMMANDS,
            "overall_pass": bool(gpu["locked"] and runtimes_ok and closures_ok and disk["ok"])}
