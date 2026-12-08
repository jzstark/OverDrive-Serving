"""Run 编排：起 adapter 子进程、握手、驱动、汇聚、校验（spec §6「目录即数据库」）。

产出 ``runs/<date>_<seq>_<tag>/{manifest.yaml, env.json, events.parquet,
run_summary.json, outputs/, artifacts/}``。
"""

import json
import hashlib
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from avh_sdk import Recorder, ipc

from . import env as env_mod
from . import manifest as manifest_mod
from .driver import Driver
from .sampler import L1Sampler
from .stream import (load_file_stream, source_time_capabilities, synthetic_stream,
                     validate_stream)
# aggregate / metrics / movement 的收尾计算已移入独立进程 avh.finalize（D11）。

#: microscope 模式下包裹 adapter 进程的 profiler（spec §5.2）。
#: 接受 20-50% 扰动，只用于 breakdown/气泡/归因，**不产出论文 latency 数字**。
NSYS_ARGS = ("profile", "--force-overwrite", "true", "--sample", "none",
             "--trace", "cuda,nvtx,osrt", "--cuda-memory-usage", "true")


def _nsys_prefix(mode, run_dir):
    """microscope 模式返回 nsys 命令前缀；production 返回空。

    nsys 缺失时**不静默降级**——manifest 要的是 microscope，拿不到 timeline 就该报错，
    否则会得到一个自称 microscope 却没有 CUPTI 数据的 run。
    """
    if mode != "microscope":
        return [], None
    # CUDA toolkit may ship an older nsys ahead of /usr/local/bin in PATH.
    # Prefer the system alternatives target, which is where the separately updated
    # Nsight Systems package installs its CLI.
    exe = (shutil.which("nsys", path="/usr/local/bin") or
           shutil.which("nsys") or
           shutil.which("nsys", path="/usr/local/cuda/bin:/usr/local/cuda-12.3/bin"))
    if exe is None:
        raise RuntimeError(
            "measurement.mode=microscope 需要 nsys，PATH 里没找到。"
            "装 Nsight Systems 或把 mode 改成 production")
    out = str(run_dir / "profile")
    return [exe, *NSYS_ARGS, "-o", out], out


def make_run_dir(runs_root, tag):
    # Adapters may change cwd while importing an upstream workload.  Their IPC
    # and artifact roots must therefore never depend on the parent's cwd.
    runs_root = Path(runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    today = date.today().strftime("%Y%m%d")
    seq = 1 + sum(1 for p in runs_root.iterdir() if p.name.startswith(today))
    run_dir = runs_root / ("%s_%03d_%s" % (today, seq, tag))
    (run_dir / "outputs").mkdir(parents=True)
    return run_dir


def make_ipc_dir(run_dir, ipc_root=None):
    """为一个 run 分配与产物目录深度无关的短 AF_UNIX socket 根。"""
    root = Path(ipc_root or os.environ.get("AVH_IPC_ROOT", "/tmp/avh-ipc"))
    token = hashlib.sha256(str(Path(run_dir).resolve()).encode()).hexdigest()[:16]
    path = root / token
    path.mkdir(parents=True, exist_ok=False)
    return path


def build_stream(spec):
    """按 manifest 加载合成流或已构建的文件流。"""
    if spec["kind"] == "file":
        stream = load_file_stream(spec["stream_dir"])
        errors = validate_stream(stream)
        if errors:
            raise ValueError("文件流校验失败: %s" % "; ".join(errors))
        return stream
    if spec["kind"] != "synthetic":
        raise NotImplementedError("未知 stream.kind=%r" % spec["kind"])
    return synthetic_stream(
        spec["n_frames"],
        source_hz=spec.get("source_hz", 10.0),
        scene_len=spec.get("scene_len"),
        stream_id=spec.get("stream_id", "synthetic"),
    )


def execute(manifest, runs_root="runs", repo_root=".", tag=None):
    m = manifest_mod.validate(dict(manifest))
    tag = tag or (m["tags"][0] if m["tags"] else m["workload"])
    run_dir = make_run_dir(runs_root, tag)
    run_id = run_dir.name
    ipc_dir = make_ipc_dir(run_dir)

    manifest_mod.dump(m, run_dir / "manifest.yaml")
    env_snapshot = env_mod.snapshot(repo_root, {"run_id": run_id})
    env_snapshot["ipc_root"] = str(ipc_dir)
    (run_dir / "env.json").write_text(
        json.dumps(env_snapshot,
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "ipc_provenance.json").write_text(
        json.dumps({"schema": "avh_ipc_provenance_v1", "ipc_root": str(ipc_dir),
                    "control": str(ipc_dir / "control.sock"),
                    "data": str(ipc_dir / "data.sock")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stream = build_stream(m["stream"])
    ctl_path, dat_path = ipc_dir / "control.sock", ipc_dir / "data.sock"
    ctl_l = ipc.Listener(ctl_path)
    dat_l = ipc.Listener(dat_path)

    prefix, profile_out = _nsys_prefix(m["measurement"]["mode"], run_dir)
    proc = subprocess.Popen(
        [*prefix,
         m["execution"].get("python", sys.executable),
         m["execution"]["adapter_main"],
         "--control", str(ctl_path),
         "--data", str(dat_path),
         "--run-id", run_id,
         "--workload", m["workload"],
         "--out-dir", str(run_dir)],
        env={**os.environ, **m["execution"].get("env", {})},
    )

    rec = Recorder(run_id, m["workload"], "core", out_dir=str(run_dir))
    # L1 常开（spec §5.2：production 也含 NVML/psutil 轻量 L1）。采样线程留在 core
    # 进程，不进 adapter——探针自己的 CPU 开销不该记在被测路径上。
    sampler = L1Sampler(
        rec, hz=float(m["measurement"].get("sampling_hz", 10.0)),
        pids=[os.getpid(), proc.pid],
        device_ids=m.get("gpu", {}).get("device_ids", [0]),
    ).start()
    summary = {}
    try:
        ctl = ctl_l.accept(timeout=120.0)
        dat = dat_l.accept(timeout=120.0)
        hello = ctl.recv(timeout=120.0)
        assert hello["type"] == "hello", hello

        # 运行前后各校一次时钟（spec §4.3）
        rec.emit("clock_sync", payload={**ipc.handshake_measure(ctl), "when": "before"})

        ctl.send({"type": "setup", "cfg": m["adapter_cfg"]})
        assert ctl.recv(timeout=1800.0)["type"] == "setup_done"

        driver = Driver(
            stream, m["arrival"], ctl, dat, rec,
            deadline_ns=int(m["measurement"]["deadline_ms"] * 1e6),
            warmup_frames=m["warmup"]["frames"],
            drain_timeout_s=m["measurement"].get("drain_timeout_s", 30.0),
            prefetch_capacity=m["replay"]["prefetch_capacity"],
        )
        summary = driver.run()

        rec.emit("clock_sync", payload={**ipc.handshake_measure(ctl), "when": "after"})
        ctl.send({"type": "teardown"})
        teardown_ack = ctl.recv(timeout=120.0)
        # D81：测量 + teardown 完成。停 L1、关事件日志，再在 profiler 导出等待**之前**原子写持久 marker
        # —— launcher latch 它进入 profiler-finalize phase（不再施加帧进展 stall guard），nsys 仍在落
        # trace 时也不会被误杀。post-measurement 协议移入 postmeasure.py（不在测量 run-path 内；见 D81
        # measurement_path_invariance_attestation：本文件在 driver.run 锚点行之前逐字节不变）。
        from . import postmeasure
        l1 = sampler.stop()
        rec.close()
        postmeasure.write_measurement_complete(
            run_dir, summary=summary, l1=l1, teardown_ack=teardown_ack, run_id=run_id, manifest=m)
        # nsys trace 导出（microscope）由独立 profiler policy + launcher 文件增长 liveness 兜底，**不再**
        # 用 drain_timeout_s 当上界；run.py 只留宽松进程内 hang-guard。production（proc 即 adapter，无
        # profile）保留 120s adapter drain 等待。
        postmeasure.await_child(proc, profile_out)
    finally:
        sampler.stop()   # 幂等：测量失败路径也确保采样线程 join
        rec.close()      # 幂等（Recorder._closed 守卫）
        for x in (ctl_l, dat_l):
            x.close()

    if profile_out:
        # microscope 收尾闸：nsys 退出码 0 且 .nsys-rep 存在非空才允许进入 finalize（否则 fail-closed）。
        postmeasure.verify_profile(profile_out, proc)

    # base = 在被测进程内已知的字段（driver 结果 + L1 校准 + run 级元数据）。
    # aggregate / artifacts / observability_coverage / cache_summary 从**已写盘的 events** 算，
    # 放进独立子进程做（D11 裁决点 4/5）——那段 pandas 收尾有 flaky C 级崩溃，隔离后只重算汇总、
    # 不重跑昂贵的 GPU 实验。
    base = dict(summary)
    base.update({
        "run_id": run_id,
        "adapter_returncode": proc.returncode,
        "mode": m["measurement"]["mode"],
        "l1_calibration": l1,
        # D10：serving 配置的保真资格随 run 落档，使表/图无法静默混用不同保真等级的结果。
        "fidelity": m.get("fidelity"),
        "profile_path": (profile_out + ".nsys-rep") if profile_out else None,
        # D32: downstream tools must see whether source-time conclusions are allowed.
        "stream_id": stream["stream_id"],
        "stream_time_capabilities": source_time_capabilities(stream),
        "ipc_root": str(ipc_dir),
    })
    summary = _finalize_with_retry(run_dir, base)
    return run_dir, summary


def _finalize_with_retry(run_dir, base, max_retries=2):
    """run 收尾汇总放独立进程，只对进程**信号崩溃**有界重试（D11 裁决点 4/5）。

    - 只重试 C 级信号崩溃（负 returncode = 被信号杀）；**非信号退出**（Python 异常/断言等真错误）
      不重试，直接抛。
    - 重试只重算**已写盘的 events**，绝不重跑 GPU 实验。
    - 有界（默认最多 2 次重试）且每次显式记录。
    - **不重试** headline invalid / 事件丢失 / 指标不通过——那些是子进程成功写出的合法结果
      （returncode 0），本函数只对信号崩溃动作。
    """
    run_dir = Path(run_dir)
    base_path = run_dir / "_base_summary.json"
    base_path.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    summary_path = run_dir / "run_summary.json"
    last = None
    for attempt in range(max_retries + 1):
        r = subprocess.run([sys.executable, "-m", "avh.finalize",
                            str(run_dir), str(base_path)])
        if r.returncode == 0 and summary_path.is_file():
            base_path.unlink()
            return json.loads(summary_path.read_text(encoding="utf-8"))
        last = r.returncode
        if r.returncode >= 0:
            raise RuntimeError(
                "run 收尾汇总失败（非信号退出码 %d，非 flaky 崩溃），不重试：%s"
                % (r.returncode, run_dir))
        print("[finalize-retry] %s：收尾汇总被信号 %d 杀（flaky C 崩溃），重试 %d/%d"
              "（只重算已写盘 events，不重跑 GPU）"
              % (run_dir.name, -r.returncode, attempt + 1, max_retries),
              file=sys.stderr, flush=True)
    raise RuntimeError(
        "run 收尾汇总在 %d 次尝试后仍被信号崩溃（末次信号 %d）：%s"
        % (max_retries + 1, -last, run_dir))
