"""M6 campaign launcher（D61 ③ commit 5a）：把 run_next 的 run_fn 接到**fresh process / fresh
container**，并机械强制 observed-only split + 产物/清理核验。

commit 5a 只做**接线与契约**（executor 可注入，单测不跑模型）；commit 5b 用真实 executor（`avh run`
/ pinned-image `docker run --gpus all`）在 observed mini/cal/dev 上跑 shadow smoke。

护栏（D61）：
- shadow 只允许 observed split（adapter_golden/calibration/dev/mini）；**机械拒绝 prospective_unseen_test**。
- shadow 不推进正式 campaign_seq、不写 production receipt，用独立 shadow namespace。
- 每 backend fresh process；MindDrive 用 pinned image ID 的 fresh container。
- 不启 nsys、不开 CARLA 闭环；只验端到端 wiring / split enforcement / 产物 / 清理。
"""

import hashlib
import json
import os
import re
import signal
import subprocess
import time
import math

import yaml

SHADOW_ALLOWED_SPLITS = frozenset({"adapter_golden", "calibration", "dev", "mini"})
PROSPECTIVE_TIER = "prospective_unseen_test"
TIMEOUT_POLICY_PATH = "manifests/m6_timeout_policy.json"
PROFILER_POLICY_PATH = "manifests/m6_profiler_policy.json"
PROC_ROOT = "/proc"
TERMINAL_FRAME_STATES = frozenset({"completed", "dropped", "cancelled"})
LIVENESS_LIFECYCLE_STATES = TERMINAL_FRAME_STATES | frozenset({"admitted"})


def enforce_observed_split(manifest, *, shadow):
    """shadow 模式机械拒绝 prospective_unseen_test（及任何非 observed split）。返回 split 名。"""
    m6 = (manifest.get("stream") or {}).get("m6_split") or {}
    split = m6.get("split")
    data_use = m6.get("data_use")
    if not shadow:
        return split
    if data_use == PROSPECTIVE_TIER or split == "test":
        raise RuntimeError("shadow 禁止消费 prospective_unseen_test（split=%s data_use=%s）"
                           % (split, data_use))
    if split not in SHADOW_ALLOWED_SPLITS:
        raise RuntimeError("shadow 只允许 observed split %s，收到 %s" % (sorted(SHADOW_ALLOWED_SPLITS), split))
    return split


def result_from_run_summary(run_dir, runtime_identity):
    """从一个完成的 run 目录的 run_summary.json 组装 run_fn 结果（success 强校验交给 campaign）。"""
    summary_path = os.path.join(run_dir, "run_summary.json")
    if not os.path.isfile(summary_path):
        return {"ok": False, "failure_class": "no_run_summary", "exit": None, "run_dir": run_dir,
                "runtime_identity": runtime_identity}
    with open(summary_path, encoding="utf-8") as fh:
        summary = json.load(fh)
    agg = summary.get("aggregate") or {}
    art = summary.get("artifacts") or {}
    sanity = agg.get("event_loss", 1) == 0
    artifact_ok = bool(art.get("ok"))
    headline_valid = bool(agg.get("headline_valid"))
    return {"ok": headline_valid and artifact_ok and sanity, "exit": 0,
            "sanity": sanity, "artifact": artifact_ok, "headline_valid": headline_valid,
            "run_dir": run_dir, "runtime_identity": runtime_identity,
            "ipc_root": summary.get("ipc_root"),
            "failure_class": None if (headline_valid and artifact_ok and sanity) else "invalid_run"}


def _dir_fingerprint(path):
    """目录身份指纹：sorted (relpath, size) 的 SHA-256（cheap，标识版本，不读全部内容）。"""
    entries = []
    for root, _dirs, files in os.walk(path):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            entries.append((os.path.relpath(fp, path), os.path.getsize(fp)))
    return hashlib.sha256(json.dumps(sorted(entries), ensure_ascii=False).encode()).hexdigest()


def _dir_content_sha256(path):
    """目录内容 SHA-256：按 relpath 排序，逐文件喂入内容（确定性，标识实际产物）。"""
    h = hashlib.sha256()
    for root, _dirs, files in os.walk(path):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            h.update(os.path.relpath(fp, path).encode())
            with open(fp, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def arrival_budget_s(arrival, n_frames):
    """D74：外生到达播放时长（秒，确定性、不乘余量）。
    fixed_rate=ceil(n/hz)；schedule=ceil(Σ seg.n/seg.hz)；saturate=0。参数非法即 fail-closed。"""
    policy = (arrival or {}).get("policy")
    if policy == "saturate":
        return 0
    if policy == "fixed_rate":
        hz = arrival.get("playback_hz")
        if not isinstance(hz, (int, float)) or isinstance(hz, bool) or hz <= 0:
            raise RuntimeError("D74 fixed_rate arrival playback_hz 非法: %r" % (hz,))
        return math.ceil(n_frames / hz)
    if policy == "schedule":
        segs = arrival.get("segments")
        if not isinstance(segs, list) or not segs:
            raise RuntimeError("D74 schedule arrival 缺 segments")
        total = 0.0
        for s in segs:
            nf, hz = (s or {}).get("n_frames"), (s or {}).get("playback_hz")
            if (not isinstance(nf, (int, float)) or isinstance(nf, bool) or nf <= 0
                    or not isinstance(hz, (int, float)) or isinstance(hz, bool) or hz <= 0):
                raise RuntimeError("D74 schedule segment 非法: %r" % (s,))
            total += nf / hz
        return math.ceil(total)
    raise RuntimeError("D74 未知/缺失 arrival policy: %r" % (policy,))


def load_timeout_policy(repo_root, manifest, runtime):
    """读取并重算 observed-derived timeout policy（v2，arrival-aware），缺失/漂移/非法即 fail-closed。

    D74 公式：processing_budget=ceil(n×spf×safety)；arrival_budget 见 ``arrival_budget_s``；
    measurement_budget=max(processing,arrival)；post_measurement_grace=max(stall, drain)；
    wall_clock_backstop=setup_timeout_s + measurement_budget + post_measurement_grace。arrival 不乘 1.5。"""
    path = os.path.join(repo_root, TIMEOUT_POLICY_PATH)
    if not os.path.isfile(path):
        raise RuntimeError("timeout policy 缺失: %s" % TIMEOUT_POLICY_PATH)
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    scale = (manifest.get("adapter_cfg") or {}).get("model_scale")
    key = runtime if scale is None else "%s:%s" % (runtime, scale)
    spec = (doc.get("policies") or {}).get(key)
    n_frames = ((manifest.get("stream") or {}).get("m6_split") or {}).get("n_frames")
    if doc.get("schema") != "m6_timeout_policy_v2" or not isinstance(spec, dict) or not n_frames:
        raise RuntimeError("timeout policy schema(须 v2)/runtime/frame binding 无效")
    for field in ("setup_minimum_s", "setup_safety_multiplier", "stall_timeout_s",
                  "observed_seconds_per_frame", "safety_multiplier",
                  "observed_summary_path", "observed_summary_sha256"):
        if field not in spec:
            raise RuntimeError("timeout policy 缺字段: %s" % field)
    if any(not isinstance(spec[k], (int, float)) or spec[k] <= 0
           for k in ("setup_minimum_s", "setup_safety_multiplier", "stall_timeout_s",
                     "observed_seconds_per_frame", "safety_multiplier")):
        raise RuntimeError("timeout policy 数值字段无效")
    summary_path = os.path.join(repo_root, spec["observed_summary_path"])
    if not os.path.isfile(summary_path):
        raise RuntimeError("timeout policy observed summary 缺失")
    with open(summary_path, "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != spec["observed_summary_sha256"]:
            raise RuntimeError("timeout policy observed summary SHA 漂移")
    with open(summary_path, encoding="utf-8") as fh:
        summary = json.load(fh)
    measured_frames = (summary.get("counts") or {}).get("outputs", 0) - summary.get("warmup_frames", 0)
    actual_spf = summary.get("t_measure_ns", 0) / 1e9 / measured_frames if measured_frames > 0 else None
    observed_setup_s = (summary.get("t_measure_start_ns", 0) - summary.get("t0_ns", 0)) / 1e9
    if not actual_spf or abs(actual_spf - spec["observed_seconds_per_frame"]) > 1e-9:
        raise RuntimeError("timeout policy observed seconds/frame 与 summary 不符")
    if spec["safety_multiplier"] < 1.5 or spec["setup_safety_multiplier"] < 1.5:
        raise RuntimeError("timeout policy safety multiplier < 1.5")
    # D74：measurement_budget = max(处理时长×1.5, 外生到达播放时长)
    processing_budget_s = math.ceil(n_frames * actual_spf * spec["safety_multiplier"])
    arrival_budget = arrival_budget_s(manifest.get("arrival"), n_frames)
    measurement_budget_s = max(processing_budget_s, arrival_budget)
    drain_s = (manifest.get("measurement") or {}).get("drain_timeout_s") or 0
    post_measurement_grace_s = max(math.ceil(spec["stall_timeout_s"]), math.ceil(drain_s))
    derived_setup_s = math.ceil(observed_setup_s * spec["setup_safety_multiplier"])
    setup_timeout_s = max(math.ceil(spec["setup_minimum_s"]), derived_setup_s)
    return {**spec, "policy_key": key, "n_frames": n_frames, "path": path,
            "arrival_policy": (manifest.get("arrival") or {}).get("policy"),
            "observed_setup_s": observed_setup_s, "derived_setup_timeout_s": derived_setup_s,
            "setup_timeout_s": setup_timeout_s,
            "processing_budget_s": processing_budget_s, "arrival_budget_s": arrival_budget,
            "measurement_budget_s": measurement_budget_s,
            "post_measurement_grace_s": post_measurement_grace_s,
            "derived_measurement_backstop_s": measurement_budget_s,
            "wall_clock_backstop_s": setup_timeout_s + measurement_budget_s + post_measurement_grace_s}


def load_profiler_policy(repo_root):
    """D81：读取独立冻结的 profiler timeout policy（与 carried run 的 canonical manifest 无关，故不改
    seq0–141 的 manifest SHA）。缺失/schema/数值非法即 fail-closed。"""
    path = os.path.join(repo_root, PROFILER_POLICY_PATH)
    if not os.path.isfile(path):
        raise RuntimeError("profiler policy 缺失: %s" % PROFILER_POLICY_PATH)
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != "m6_profiler_policy_v1":
        raise RuntimeError("profiler policy schema 须 m6_profiler_policy_v1")
    for k in ("profiler_stall_timeout_s", "profiler_finalize_backstop_s"):
        v = doc.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
            raise RuntimeError("profiler policy 字段 %s 非法: %r" % (k, v))
    return {"profiler_stall_timeout_s": doc["profiler_stall_timeout_s"],
            "profiler_finalize_backstop_s": doc["profiler_finalize_backstop_s"], "path": path}


def _child_pids(pid):
    """从 procfs 递归枚举子进程；进程并发退出时按当前可见快照返回。"""
    found, pending = set(), [pid]
    while pending:
        parent = pending.pop()
        try:
            with open(os.path.join(PROC_ROOT, str(parent), "task", str(parent), "children"),
                      encoding="ascii") as fh:
                children = [int(x) for x in fh.read().split()]
        except (OSError, ValueError):
            continue
        for child in children:
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def _is_nsys_process(pid):
    try:
        with open(os.path.join(PROC_ROOT, str(pid), "comm"), encoding="utf-8") as fh:
            comm = fh.read().strip().lower()
        with open(os.path.join(PROC_ROOT, str(pid), "cmdline"), "rb") as fh:
            argv0 = fh.read().split(b"\0", 1)[0].decode("utf-8", errors="replace").lower()
    except OSError:
        return False
    return comm.startswith("nsys") or os.path.basename(argv0).startswith("nsys")


def _nsys_io_fingerprint(root_pid):
    """汇总 root 后代中 nsys 进程树的 wchar/write_bytes；不可读时保守返回零。"""
    descendants = _child_pids(root_pid)
    nsys_roots = {pid for pid in descendants if _is_nsys_process(pid)}
    tracked = set(nsys_roots)
    for pid in nsys_roots:
        tracked.update(_child_pids(pid))
    wchar = write_bytes = 0
    for pid in tracked:
        try:
            with open(os.path.join(PROC_ROOT, str(pid), "io"), encoding="ascii") as fh:
                io = dict(line.rstrip().split(": ", 1) for line in fh if ": " in line)
            wchar += int(io.get("wchar", 0))
            write_bytes += int(io.get("write_bytes", 0))
        except (OSError, ValueError):
            continue
    return wchar, write_bytes


def _profiler_fingerprint(run_dir, root_pid):
    """D81：trace 文件 + nsys 后代 I/O 的联合活性指纹。

    文件尚未 flush 时，nsys 的 ``wchar``/``write_bytes`` 单调增长仍能证明导出在推进；只有文件和
    nsys I/O 都不变才可累计 stall。不能仅凭"进程还活着"当进展。"""
    total, mtime = 0, 0
    try:
        for n in os.listdir(run_dir):
            if n.startswith("profile"):
                st = os.stat(os.path.join(run_dir, n))
                total += st.st_size
                if st.st_mtime_ns > mtime:
                    mtime = st.st_mtime_ns
    except OSError:
        pass
    return (total, mtime, *_nsys_io_fingerprint(root_pid))


def _new_run_dir(runs_root, tag, before):
    root = os.path.abspath(os.path.expanduser(runs_root))
    # The child imports the workload before it reaches run.make_run_dir().  A new
    # campaign root legitimately does not exist during that setup interval.
    if not os.path.isdir(root):
        return None
    found = [os.path.join(root, n) for n in os.listdir(root)
             if n.endswith("_" + tag) and os.path.join(root, n) not in before]
    return found[0] if len(found) == 1 else None


def _liveness_progress(event_path, offset=0):
    """读取新增 core events，返回 (新 offset, 新的 supervisor 进展数)。

    D68: core owns admission and receipt, while adapter owns its ``completed`` timestamp.
    An ``admitted`` lifecycle exits setup; a core ``output_received`` counter proves forward
    progress.  Legacy core terminal lifecycle records remain valid progress.  This helper is
    strictly for supervisor liveness and does not alter metric/deadline timestamp semantics.
    """
    if not event_path or not os.path.isfile(event_path):
        return offset, 0
    n = 0
    with open(event_path, encoding="utf-8") as fh:
        fh.seek(offset)
        for line in fh:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            payload = event.get("payload") or {}
            if (event.get("event_type") == "frame_lifecycle"
                    and payload.get("state") in LIVENESS_LIFECYCLE_STATES):
                n += 1
            elif event.get("event_type") == "counter" and payload.get("name") == "output_received":
                n += 1
        return fh.tell(), n


def _kill_process_group(proc):
    """timeout 后杀整个 fresh-process group，再 wait，避免 adapter 成为 cleanup race。"""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    except ProcessLookupError:
        pass


def _read_capture(path, max_bytes=None):
    """读取子进程 stdout/stderr 捕获文件（可选有界 tail）；失败返回空串。"""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            if max_bytes is not None and size > max_bytes:
                fh.seek(size - max_bytes)
            data = fh.read()
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def _run_with_liveness(cmd, *, env, runs_root, tag, policy, poll_s=2.0,
                       is_microscope=False, profiler_policy=None, measurement_identity=None):
    """D66：setup 上限 + terminal-frame stall guard + observed-derived wall backstop。

    D70：子进程 stdout/stderr 写 run-local 文件而非 PIPE——无人排空的 PIPE 在 ~64KiB 填满后会
    永久阻塞子进程的 write()（adapter stderr 死锁，详见 DECISIONS.md D70）。

    D81：三阶段。PHASE M（测量）：setup + 帧进展 stall + wall_clock_backstop。测量完成的锚点是
    ``_measurement_complete.json``（run.py 在 teardown ACK 后、profiler 导出等待**之前**原子写），比
    D76 的 transient ``_base_summary.json`` 更早且持久。PHASE P（profiler-finalize，仅 microscope、
    ``_base_summary.json`` 出现前）：nsys 把整段 trace 落成 ``.nsys-rep``，看 ``profile*`` 文件增长
    做 liveness——``profiler_stall_timeout_s`` 内无增长判卡死，``profiler_finalize_backstop_s``（从
    测量完成起）为绝对上界；此阶段**不**施加帧进展 stall guard，也**不**用 driver 的 drain_timeout_s。
    PHASE F（finalize）：有界聚合，无帧进展/无 profile 增长——production 仅 wall_clock_backstop 兜底
    （D76 不变），microscope 由 profiler_finalize_backstop 兜底。microscope 的 post-measurement 阶段
    不再受全局 wall_clock_backstop（那是为测量算的、微观测量很短），否则长 trace 导出会被误杀。
    """
    root = os.path.abspath(os.path.expanduser(runs_root))
    os.makedirs(root, exist_ok=True)
    before = {os.path.join(root, n) for n in os.listdir(root)} if os.path.isdir(root) else set()
    out_path = os.path.join(root, "%s.stdout.log" % tag)
    err_path = os.path.join(root, "%s.stderr.log" % tag)
    fout, ferr = open(out_path, "w+b"), open(err_path, "w+b")
    proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr,
                            env=env, start_new_session=True)
    started, run_dir, offset, last_progress = time.monotonic(), None, 0, None
    measurement_done = False   # D81：_measurement_complete.json（或 _base_summary.json）出现即锁定测量完成
    base_summary_seen = False  # D81：finalize 已开始（transient marker，latch）
    mc_at = None               # D81：测量完成的 monotonic 时刻（profiler backstop 计时起点）
    profiler_progress_at = None
    last_profile_fp = None
    failure = None
    while proc.poll() is None:
        now = time.monotonic()
        if run_dir is None:
            run_dir = _new_run_dir(root, tag, before)
        if run_dir is None:
            if now - started > policy["setup_timeout_s"]:
                failure = "setup_timeout"
                break
        else:
            if os.path.exists(os.path.join(run_dir, "_base_summary.json")):
                base_summary_seen = True
            mc_path = os.path.join(run_dir, "_measurement_complete.json")
            mc = os.path.exists(mc_path)
            if mc:
                try:
                    from . import postmeasure
                    if measurement_identity is None:
                        raise RuntimeError("launcher 缺 expected measurement identity")
                    # D82：campaign/tag 的逻辑 run_id 与 run.py 写入 event/marker/summary 的物理
                    # run-dir ID 是两个身份。_new_run_dir 已要求唯一新目录且后缀绑定 tag；这里再显式
                    # 复验该映射，然后只用物理 basename 替换 expected identity 的 run_id。其余冻结
                    # manifest/split 字段仍由调用前传入的 identity 严格逐字段比较。
                    physical_run_id = os.path.basename(run_dir.rstrip(os.sep))
                    logical_run_id = measurement_identity.get("run_id")
                    if (not logical_run_id or
                            (physical_run_id != logical_run_id and
                             not physical_run_id.endswith("_" + logical_run_id))):
                        raise RuntimeError("物理 run-dir ID 未绑定 campaign 逻辑 run_id")
                    expected_identity = dict(measurement_identity)
                    expected_identity["run_id"] = physical_run_id
                    postmeasure.validate_measurement_complete(mc_path, expected_identity)
                except RuntimeError:
                    failure = "profiler_finalize_marker_invalid"
                    break
            if not measurement_done and (mc or base_summary_seen):
                # 测量 + teardown 完成。此后帧进展 stall guard 不再适用（否则 finalize/profiler 大文件
                # 被误判 stall 而 SIGTERM，见 seq99/seq142）。latch 防止 marker 抖动。
                measurement_done = True
                mc_at = now
                profiler_progress_at = now
            if not measurement_done:
                # PHASE M：core pid 未知，run_dir 出现后再定位唯一 core JSONL。
                core_logs = [os.path.join(run_dir, x) for x in os.listdir(run_dir)
                             if x.startswith("events.core.") and x.endswith(".jsonl")]
                advanced = 0
                if core_logs:
                    offset, advanced = _liveness_progress(core_logs[0], offset)
                if advanced:
                    last_progress = now
                elif last_progress is None and now - started > policy["setup_timeout_s"]:
                    failure = "setup_timeout"
                    break
                elif last_progress is not None and now - last_progress > policy["stall_timeout_s"]:
                    failure = "stall_timeout"
                    break
            elif is_microscope and not base_summary_seen:
                # PHASE P：nsys 落 trace。profile* 文件增长=进展；无增长超 profiler_stall→卡死；
                # 总时长超 profiler_finalize_backstop→绝对上界。
                fp = _profiler_fingerprint(run_dir, proc.pid)
                if last_profile_fp is None or fp != last_profile_fp:
                    last_profile_fp = fp
                    profiler_progress_at = now
                elif now - profiler_progress_at > profiler_policy["profiler_stall_timeout_s"]:
                    failure = "profiler_finalize_stall"
                    break
                if now - mc_at > profiler_policy["profiler_finalize_backstop_s"]:
                    failure = "profiler_finalize_backstop"
                    break
            elif is_microscope:
                # PHASE F（microscope）：profiler 已完、finalize 中——仅 profiler_finalize_backstop 兜底。
                if now - mc_at > profiler_policy["profiler_finalize_backstop_s"]:
                    failure = "profiler_finalize_backstop"
                    break
            # else PHASE F（production）：D76——不施加帧进展 stall，仅下方 wall_clock_backstop 兜底。
        # 全局 wall backstop：测量阶段总在；microscope 的 post-measurement 改由 profiler backstop 兜底
        # （长 trace 导出不得被为短测量算的 wall backstop 误杀，D81）。
        if not (measurement_done and is_microscope):
            if now - started > policy["wall_clock_backstop_s"]:
                failure = "wall_clock_backstop_timeout"
                break
        time.sleep(poll_s)
    # PHASE P 自然非零退出：nsys 退出码≠0 或 .nsys-rep 缺失/空 → run.py verify_profile 抛 → core exit≠0。
    # 此时无 _base_summary、有 _measurement_complete → 归 profiler_finalize_nonzero_exit（非 launcher 杀）。
    if (failure is None and is_microscope and run_dir and proc.returncode not in (0, None)
            and os.path.exists(os.path.join(run_dir, "_measurement_complete.json"))
            and not os.path.exists(os.path.join(run_dir, "_base_summary.json"))):
        failure = "profiler_finalize_nonzero_exit"
    if failure and proc.poll() is None:
        _kill_process_group(proc)   # SIGTERM(+SIGKILL) 并 wait，已 reap
    # 正常退出/自然非零退出时 poll() 已 reap 并置 returncode；launcher 杀路径由 _kill_process_group reap。
    fout.close()
    ferr.close()
    out = _read_capture(out_path)
    err = _read_capture(err_path, max_bytes=1 << 20)
    return proc.returncode, out, err, failure, run_dir


_FRAME_JSON_RE = re.compile(r"frame_(\d+)\.json$")


def verify_precomputed_inputs(prov, *, expected_stream_sha256=None, expected_frame_count=None):
    """D65：**重算实际 inputs 目录**并逐项核验（不重跑模型）。返回 errors 列表（空=通过）。
    覆盖：目录存在 / 文件数 / 内容 SHA / processor fingerprint / frame IDs+count / bound stream。"""
    errors = []
    out_dir = os.path.expanduser(prov.get("output_dir") or "")
    if not out_dir or not os.path.isdir(out_dir):
        return ["inputs 目录不存在: %s" % out_dir]
    n = sum(len(files) for _r, _d, files in os.walk(out_dir))
    if n != prov.get("n_input_files"):
        errors.append("文件数 %d != provenance %s" % (n, prov.get("n_input_files")))
    if _dir_content_sha256(out_dir) != prov.get("output_content_sha256"):
        errors.append("output_content_sha256 不符（内容被改）")
    proc = os.path.expanduser(prov.get("processor_path") or "")
    if not os.path.isdir(proc):
        errors.append("processor 目录不存在: %s" % proc)
    elif _dir_fingerprint(proc) != prov.get("processor_fingerprint_sha256"):
        errors.append("processor fingerprint 漂移")
    _matches = (_FRAME_JSON_RE.match(f) for _r, _d, files in os.walk(out_dir) for f in files)
    fids = sorted(int(m.group(1)) for m in _matches if m)
    if len(fids) != prov.get("source_frame_count"):
        errors.append("input frame 数 %d != source_frame_count %s" % (len(fids), prov.get("source_frame_count")))
    if hashlib.sha256(json.dumps(fids).encode()).hexdigest() != prov.get("source_frame_id_sha256"):
        errors.append("frame ID 集合与 provenance 不符（frame-ID tamper）")
    if expected_stream_sha256 and prov.get("source_stream_sha256") != expected_stream_sha256:
        errors.append("source_stream_sha256 与 bound stream 不符")
    if expected_frame_count is not None and prov.get("source_frame_count") != expected_frame_count:
        errors.append("source_frame_count %s != bound stream %s" % (prov.get("source_frame_count"),
                                                                    expected_frame_count))
    return errors


def build_impromptu_inputs(stream_dir, processor_path, output_dir, *, prep_fn, model_view,
                           builder_git_sha=None):
    """Impromptu full serving-input 的 provenance 冻结包装：冻结 source-stream / processor(model-view) /
    输出内容 SHA。``prep_fn(stream_dir, processor_path, output_dir)`` 实际预处理（注入；真实=impromptu env
    的 prep_vllm_inputs，offline/local-files-only）。**builder 本身不跑模型、不看输出质量。**"""
    from . import stream as stream_mod

    frames = stream_mod.load_file_stream(stream_dir)["frames"]
    source_stream_sha = stream_mod.stream_hash(frames)
    processor_fingerprint = _dir_fingerprint(os.path.expanduser(processor_path))
    prep_fn(stream_dir, processor_path, output_dir)   # 只做 processor 预处理，不启模型
    output_content_sha = _dir_content_sha256(output_dir)
    n_inputs = sum(len(files) for _r, _d, files in os.walk(output_dir))
    return {
        "schema": "m6_impromptu_input_provenance_v1",
        "source_stream_dir": str(stream_dir), "source_stream_sha256": source_stream_sha,
        "processor_path": str(processor_path), "processor_fingerprint_sha256": processor_fingerprint,
        "model_view": model_view, "output_dir": str(output_dir),
        "output_content_sha256": output_content_sha, "n_input_files": n_inputs,
        "builder_git_sha": builder_git_sha,
        "boundary": "processor-only preprocessing; model NOT run, output quality NOT inspected",
    }


MINDDRIVE_MOUNTS = {
    "data": "/opt/MindDrive/data", "ckpts": "/opt/MindDrive/ckpts",
    "Bench2DriveZoo": "/opt/MindDrive/Bench2DriveZoo",
}
MINDDRIVE_HOST_ROOT = "/home/stark/Code/overdrive_upstream/MindDrive"


def _runtime_identity(runtime):
    from . import preflight as pf
    snap = pf.runtime_snapshot(runtime)
    ident = "%s@pip:%s+git:%s" % (runtime, (snap.get("pip_freeze_sha256") or "")[:12],
                                  (snap.get("repo_code_git_sha") or "")[:8])
    if runtime == "minddrive_container":
        ident += "+img:%s" % (snap.get("container_image_id") or "")[7:23]
    return ident


# 明确 infra 启动失败的 stderr 特征（进入 measurement 前）；命中 → typed infra（可重试）。
_INFRA_STDERR = ("af_unix", "address already in use", "connection refused", "cannot connect",
                 "ipc", "socket", "carlaue4", "cuda_error_not_initialized", "nccl error",
                 "docker: error", "cannot start", "no cuda-capable device")


def _classify_exec_failure(stderr, timed_out, before_measurement):
    if timed_out:
        return "transient_runtime_infrastructure"
    low = (stderr or "").lower()
    if before_measurement and ("brokenpipeerror" in low or "broken pipe" in low):
        # D67: the adapter failed while establishing the core↔adapter control plane;
        # this is retryable infrastructure, not a model/data result.
        return "ipc_startup_failure"
    if any(p in low for p in _INFRA_STDERR):
        return "adapter_start_failure_before_measurement"
    return "hard_execution_failure" if before_measurement else "invalid_run"


def _before_measurement(run_dir):
    """只读事件元数据判断是否曾进入 frame 测量；绝不读取/持久化模型输出。"""
    if not run_dir or not os.path.isdir(run_dir):
        return True
    for name in os.listdir(run_dir):
        if not (name.startswith("events.") and name.endswith(".jsonl")):
            continue
        try:
            with open(os.path.join(run_dir, name), encoding="utf-8") as fh:
                for line in fh:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if (event.get("event_type") == "frame_output"
                            or event.get("frame_id") is not None):
                        return False
        except OSError:
            continue
    return True


def _child_log_diagnostic(text, *, permit_tail):
    """D67: bounded child diagnostics; raw model-facing output never enters a receipt."""
    text = text or ""
    doc = {"bytes": len(text.encode("utf-8")),
           "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    if permit_tail:
        doc["tail"] = text[-2000:]
    else:
        doc["tail_redacted"] = True
    return doc


def _failure_result(fc, exit_code, stdout, stderr, run_dir, runtime_identity, **extra):
    before = _before_measurement(run_dir)
    phase = "setup" if before else "measurement_or_finalize"
    return {"ok": False, "failure_class": fc, "exit": exit_code,
            "error": (stderr or stdout or "")[-800:], "run_dir": run_dir,
            "runtime_identity": runtime_identity, "phase": phase,
            "diagnostics": {
                "child_stdout": _child_log_diagnostic(stdout, permit_tail=before),
                "child_stderr": _child_log_diagnostic(stderr, permit_tail=before),
            }, **extra}


def default_executor(record, manifest, runs_root, repo_root):
    """真实 executor（D63/D64）：conda → fresh `avh run` 子进程；MindDrive → pinned image fresh
    `docker run --gpus all`。**返回 result dict**（不为 run 失败抛异常）；typed infra failure →
    可重试，其余 hard；workload-aware 超时。"""
    import subprocess
    import tempfile
    from . import postmeasure
    from . import preflight as pf

    runtime, run_id = record["runtime"], record["run_id"]
    ident = _runtime_identity(runtime)
    try:
        policy = load_timeout_policy(repo_root, manifest, runtime)
    except RuntimeError as e:
        return {"ok": False, "failure_class": "timeout_policy_unavailable", "exit": None,
                "error": str(e), "runtime_identity": ident}

    # D81：microscope 才有 nsys profiler-finalize 阶段；加载独立冻结的 profiler policy（fail-closed）。
    is_microscope = ((manifest.get("measurement") or {}).get("mode") == "microscope")
    profiler_policy = None
    if is_microscope:
        try:
            profiler_policy = load_profiler_policy(repo_root)
        except RuntimeError as e:
            return {"ok": False, "failure_class": "profiler_policy_unavailable", "exit": None,
                    "error": str(e), "runtime_identity": ident}

    def _fail(fc, exit_code, stdout="", stderr="", run_dir=None, **extra):
        return _failure_result(fc, exit_code, stdout, stderr, run_dir, ident, **extra)

    def _timeout_fail(kind, rc, run_dir):
        # D81：profiler-finalize 阶段的 typed 失败如实标 phase=profiler_finalize（不再误标测量前失败）。
        phase = "profiler_finalize" if kind.startswith("profiler_finalize") else "measurement_or_finalize"
        dec = "D81" if phase == "profiler_finalize" else "D66"
        return _fail(kind, rc, stderr="%s %s" % (dec, kind), run_dir=run_dir,
                     primary_failure_class=kind, timeout_policy=policy, phase=phase)

    if runtime != "minddrive_container":
        runtime_python = pf.RUNTIME_SPECS[runtime]["python"]
        cmd = [runtime_python, "-m", "avh.cli", "run", record["manifest_path"],
               "--runs-root", runs_root, "--tag", run_id, "--repo-root", repo_root]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(repo_root, "harness/core"), repo_root])
        rc, out, err, timeout_kind, _run_dir = _run_with_liveness(
            cmd, env=env, runs_root=runs_root, tag=run_id, policy=policy,
            is_microscope=is_microscope, profiler_policy=profiler_policy,
            measurement_identity=postmeasure.measurement_identity(run_id, manifest))
        if timeout_kind:
            return _timeout_fail(timeout_kind, rc, _run_dir)
        if rc != 0:
            before = _before_measurement(_run_dir)
            return _fail(_classify_exec_failure(err or out, False, before), rc, out, err, _run_dir)
        summary_lines = out.strip().splitlines()
        if not summary_lines:
            return _fail("no_run_summary", rc, out, err, _run_dir)
        result = result_from_run_summary(summary_lines[-1], ident)
        if not result.get("ok"):
            return _failure_result(result.get("failure_class"), result.get("exit"), out, err,
                                   _run_dir or result.get("run_dir"), ident)
        return result

    # MindDrive：pinned image fresh container
    image = pf.RUNTIME_SPECS["minddrive_container"]["container_image_id"]
    host_stream = os.path.expanduser(manifest["stream"]["stream_dir"])
    stream_name = os.path.basename(host_stream.rstrip("/"))
    cruns = os.path.abspath(runs_root)
    os.makedirs(os.path.join(cruns, "streams"), exist_ok=True)
    dst = os.path.join(cruns, "streams", stream_name)
    if not os.path.exists(dst):
        subprocess.run(["cp", "-r", host_stream, dst], check=True)
    m = dict(manifest)
    m["stream"] = dict(manifest["stream"], stream_dir="/runs/streams/%s" % stream_name)
    mf = tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=cruns, delete=False)
    yaml.safe_dump(m, mf, allow_unicode=True, sort_keys=False)
    mf.close()
    docker = ["docker", "run", "--rm", "--gpus", "all", "-v", "%s:/runs" % cruns]
    for sub, dest in MINDDRIVE_MOUNTS.items():
        docker += ["-v", "%s/%s:%s:ro" % (MINDDRIVE_HOST_ROOT, sub, dest)]
    inner = ("cd /opt/OverDrive && /opt/conda/envs/avh/bin/avh run /runs/%s "
             "--runs-root /runs --repo-root /opt/OverDrive --tag %s" % (os.path.basename(mf.name), run_id))
    rc, out, err, timeout_kind, _run_dir = _run_with_liveness(
        docker + [image, "bash", "-lc", inner], env=dict(os.environ), runs_root=cruns,
        tag=run_id, policy=policy, is_microscope=is_microscope, profiler_policy=profiler_policy,
        measurement_identity=postmeasure.measurement_identity(run_id, m))
    if timeout_kind:
        return _timeout_fail(timeout_kind, rc, _run_dir)
    if rc != 0:
        before = _before_measurement(_run_dir)
        fc = "container_start_failure_before_measurement" if any(
            x in (err or "").lower() for x in ("docker: error", "cannot start", "no cuda")) \
            else _classify_exec_failure(err or out, False, before)
        return _fail(fc, rc, out, err, _run_dir)
    summary_lines = out.strip().splitlines()
    if not summary_lines:
        return _fail("no_run_summary", rc, out, err, _run_dir)
    container_run = summary_lines[-1]
    result = result_from_run_summary(os.path.join(cruns, os.path.relpath(container_run, "/runs")), ident)
    if not result.get("ok"):
        return _failure_result(result.get("failure_class"), result.get("exit"), out, err,
                               _run_dir or result.get("run_dir"), ident)
    return result


def default_cleanup_check(record):
    """D64 #6：post-run 残留核验——无 GPU compute apps、无残留 minddrive 容器。返回残留描述或 None。"""
    import subprocess
    residual = []
    rc, out, _ = _rc(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    if rc == 0 and out.strip():
        residual.append("gpu_compute_apps:%s" % out.split()[0:3])
    rc, out, _ = _rc(["docker", "ps", "--format", "{{.Image}}"])
    if rc == 0 and "minddrive" in out.lower():
        residual.append("leftover_minddrive_container")
    return "; ".join(residual) if residual else None


def _rc(cmd):
    import subprocess
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.SubprocessError):
        return None, "", ""


def make_run_fn(execute_fn, *, repo_root, runs_root, shadow, gpu_check=None, cleanup_check=None):
    """返回 campaign.run_next 用的 run_fn(record)->result。

    ``execute_fn(record, manifest, runs_root, repo_root)`` 实际启动 run（fresh process/container），
    返回 (run_dir, runtime_identity)。注入以便单测不跑模型。``gpu_check`` / ``cleanup_check`` 为前后
    GPU lock 与残留清理核验回调（缺省跳过）。
    """
    def run_fn(record):
        with open(record["manifest_path"], encoding="utf-8") as fh:
            manifest = yaml.safe_load(fh)
        enforce_observed_split(manifest, shadow=shadow)   # 护栏：shadow 拒绝 test
        if gpu_check and not gpu_check():
            return {"ok": False, "failure_class": "transient_runtime_infrastructure",
                    "exit": None, "error": "GPU lock 前置核验失败"}
        res = execute_fn(record, manifest, runs_root, repo_root)
        # execute_fn 可返回 (run_dir, identity)（注入测试）或完整 result dict（default_executor）
        result = result_from_run_summary(*res) if isinstance(res, tuple) else res
        if cleanup_check:   # D64 #6：post-run 残留核验（GPU/进程/容器）
            residual = cleanup_check(record)
            if residual:
                # D66：cleanup 是附属状态，绝不能覆盖 timeout 等主失败原因。
                if result.get("failure_class"):
                    result = {**result, "cleanup_status": "residual_after_grace", "residual": residual}
                else:
                    result = {**result, "ok": False, "failure_class": "residual_not_cleaned",
                              "cleanup_status": "residual_after_grace", "residual": residual}
            else:
                result = {**result, "cleanup_status": "clean"}
        return result
    return run_fn
