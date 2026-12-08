"""D81：测量之后（post-measurement）的 profiler-finalize 协议。

本模块的一切都在 `summary = driver.run()` 返回**之后**运行——即 carry-forward "测量 run-path"
不变量的锚点之后。它做两件事：

1. **持久 marker**：teardown ACK + 停 L1 sampler + 关事件日志后，原子写 `_measurement_complete.json`
   （driver counts/timestamps、L1 calibration、teardown ACK、run/manifest 身份）。写在 profiler 导出等待
   **之前**，好让 launcher 在 nsys 仍在落 trace 时就进入 profiler-finalize phase（不再施加帧进展 stall
   guard）。marker 是持久的（不 unlink），供未来 recovery 合约无重跑重建 base。

2. **有界等待 + 校验**：microscope 下 `proc` 是包裹 adapter 的 nsys；它把整段 trace 落成 `.nsys-rep` 的
   耗时随 trace 体积增长（SGLang ~1.8GB → >180s），**与 driver 的 `drain_timeout_s` 无关**。故这里不再用
   `drain_timeout_s` 当上界：真正的 profiler liveness / backstop 由 launcher（文件增长）+ 独立 profiler
   policy 施加；run.py 只留一个宽松的进程内 hang-guard，使脱离 launcher 的直跑 `avh run` 不至无限挂起。
   nsys 退出码必须为 0 且最终 `.nsys-rep` 存在且非空，才允许进入 finalize（否则 fail-closed）。

`drain_timeout_s` 自此**只**表示 adapter 排空上限（driver 内部语义，未改）；production（proc 即 adapter、
无 profile）保留历史上的 120s adapter drain 等待。
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

#: 持久 marker 文件名；launcher latch 它进入 profiler-finalize phase，未来 recovery 亦读它。
MEASUREMENT_COMPLETE = "_measurement_complete.json"

#: run.py 进程内的 profiler 等待 hang-guard（仅防脱离 launcher 的直跑无限挂起）。campaign 路径下
#: launcher 的 profiler_finalize_backstop_s（更小）才是真正的权威上界。
PROFILER_INNER_HANG_GUARD_S = 3600

#: production（无 profile）teardown 后等 adapter 退出的历史上界，保持不变。
ADAPTER_DRAIN_WAIT_S = 120


def _canonical_sha(obj):
    """与 campaign canonical manifest SHA 完全相同的确定性编码。"""
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def measurement_identity(run_id, manifest):
    """构造 marker 必须绑定的 run/manifest/split 身份；缺字段即 fail-closed。"""
    execution = manifest.get("execution") or {}
    measurement = manifest.get("measurement") or {}
    split = (manifest.get("stream") or {}).get("m6_split") or {}
    fields = {
        "run_id": run_id,
        "manifest_sha256": _canonical_sha(manifest),
        "workload": manifest.get("workload"),
        "variant": manifest.get("variant"),
        "backend": execution.get("backend"),
        "mode": measurement.get("mode"),
        "stream_split": split.get("split"),
        "stream_n_frames": split.get("n_frames"),
        "stream_scene_count": split.get("scene_count"),
        "split_sha256": split.get("sha256"),
    }
    missing = [k for k, v in fields.items() if v is None]
    if missing:
        raise RuntimeError("measurement-complete identity 缺字段: %s" % ", ".join(missing))
    return fields


def validate_measurement_complete(path, expected_identity):
    """核验持久 marker 的 schema、teardown ACK 与冻结身份；任一漂移立即失败。"""
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise RuntimeError("measurement-complete marker 不可读: %s" % exc)
    if doc.get("schema") != "m6_measurement_complete_v1":
        raise RuntimeError("measurement-complete marker schema 无效")
    ack = doc.get("teardown_ack")
    if not isinstance(ack, dict) or ack.get("type") != "teardown_done":
        raise RuntimeError("measurement-complete marker 缺有效 teardown_done ACK")
    if doc.get("identity") != expected_identity:
        raise RuntimeError("measurement-complete identity 与预期 manifest/split 不一致")
    return doc


def write_measurement_complete(run_dir, *, summary, l1, teardown_ack, run_id, manifest):
    """原子持久化测量完成 marker（在 profiler 导出等待之前）。

    仅在 teardown 握手成功后调用（测量失败绝不写）。原子性=写临时文件再 `os.replace`（同目录内）。"""
    if not isinstance(teardown_ack, dict) or teardown_ack.get("type") != "teardown_done":
        raise RuntimeError("未收到有效 teardown_done ACK，不得写 measurement-complete marker")
    run_dir = Path(run_dir)
    identity = measurement_identity(run_id, manifest)
    doc = {
        "schema": "m6_measurement_complete_v1",
        "run_id": run_id,
        "workload": manifest.get("workload"),
        "mode": (manifest.get("measurement") or {}).get("mode"),
        "teardown_ack": teardown_ack,
        "identity": identity,
        "driver_summary": summary,          # driver.run() 的 counts + 时间戳
        "l1_calibration": l1,
    }
    tmp = run_dir / (MEASUREMENT_COMPLETE + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(run_dir / MEASUREMENT_COMPLETE))


def await_child(proc, profile_out):
    """等子进程退出。microscope（proc=nsys）用宽松进程内 hang-guard（launcher 才是真权威）；
    production（proc=adapter）保留 120s adapter drain 上界。超上界则杀子进程并抛（fail-closed）。"""
    wait_s = PROFILER_INNER_HANG_GUARD_S if profile_out else ADAPTER_DRAIN_WAIT_S
    try:
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RuntimeError(
            "post-measurement 等子进程退出超过 %ds（profile=%s）；已杀子进程"
            % (wait_s, bool(profile_out)))


def verify_profile(profile_out, proc):
    """microscope 收尾闸：nsys 必须退出码 0 且最终 `.nsys-rep` 存在且非空，否则 fail-closed。"""
    rep = Path(profile_out + ".nsys-rep")
    if proc.returncode != 0:
        raise RuntimeError(
            "nsys 退出码 %s != 0；microscope run 的 profiler-finalize 失败，不得伪装成完成 run"
            % proc.returncode)
    if not rep.is_file() or rep.stat().st_size == 0:
        raise RuntimeError(
            "nsys 未生成非空 %s；microscope run 不得伪装成带 profile 的完成 run" % rep)
