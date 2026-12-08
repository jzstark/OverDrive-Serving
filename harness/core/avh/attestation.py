"""D81 `measurement_path_invariance_attestation_v1`——carry-forward 方案 1 的**机械** gate。

背景：D81 的修复必须改 `run.py`（bug 在 teardown 后的 profiler 等待；`_measurement_complete.json`
也只能由 core 进程写）。但 `run.py` 属 carry-forward 的"测量 run-path"，其变更本会让 seq0–141 全部
fail-closed；而测量输出非确定，无法像 finalize 那样用逐字节等价豁免。

方案 1（用户裁决，不接受纯文字背书）：`run.py` 仍属测量路径，但允许**经机械 attestation 背书的
post-measurement-only 变更**。核验（全部机械、可复算）：

1. 以旧冻结 commit（epoch，= `b1525d5`）为基准；`run.py` 中定位**唯一锚点** ``summary = driver.run()``。
2. 对**文件开头至该锚点行结束**的完整字节算 SHA-256，旧/新必须完全相同 → D81 变更全在锚点之后
   （真正的 scheduling/IPC/model-output 路径逐字节不变）。
3. 除 `run.py` 外，其他测量 run-path 文件（driver/stream/sampler/env/manifest/sdk/adapter）在
   epoch..HEAD 必须**零变化**。
4. profiler helper 必须在显式 post-measurement allowlist 内；attestation 绑定 old/new commit、old/new
   prefix SHA、唯一锚点、允许变化文件、`D81`、profiler policy SHA。

等价类型显式命名 `post_measurement_profiler_protocol_only`（不再冒充 `monotonic_timeout_relaxation`）。
"""

import hashlib
import os
import subprocess

SCHEMA = "measurement_path_invariance_attestation_v1"
EQUIVALENCE_KIND = "post_measurement_profiler_protocol_only"
ANCHOR = "summary = driver.run()"
ATTESTED_RUN_PATH_FILE = "harness/core/avh/run.py"
PROFILER_HELPER = "harness/core/avh/postmeasure.py"


def _git_show(repo_root, commit, path):
    r = subprocess.run(["git", "-C", str(repo_root), "show", "%s:%s" % (commit, path)],
                       capture_output=True, timeout=30)
    if r.returncode != 0:
        raise ValueError("git show %s:%s 失败: %s"
                         % (commit, path, r.stderr.decode("utf-8", "replace").strip()))
    return r.stdout


def _prefix_through_anchor(content, anchor=ANCHOR):
    """返回 content（bytes）从开头到**唯一**锚点行结束（含该行换行）的前缀。

    锚点缺失或重复即 fail-closed——attestation 的整个不变量都锚在"唯一锚点"上，锚点不唯一则前缀
    的语义边界不明确。"""
    a = anchor.encode("utf-8") if isinstance(anchor, str) else anchor
    n = content.count(a)
    if n != 1:
        raise ValueError("锚点 %r 在文件中出现 %d 次（须唯一）" % (anchor, n))
    idx = content.index(a)
    nl = content.find(b"\n", idx)
    end = len(content) if nl == -1 else nl + 1
    return content[:end]


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _run_path_files_changed(changed, globs):
    return [f for f in changed
            if any(f == g or (g.endswith("/") and f.startswith(g)) for g in globs)]


def verify_measurement_path_invariance(repo_root, epoch, head, changed, run_path_globs, att,
                                       *, read_file_at=None):
    """机械核验 measurement_path_invariance_attestation_v1。任一不符即 raise（fail-closed）；
    全过返回核验证据 dict。``read_file_at(commit, path)->bytes`` 可注入（默认 ``git show``）以便 hermetic 测试。"""
    read_file_at = read_file_at or (lambda commit, path: _git_show(repo_root, commit, path))
    if not isinstance(att, dict) or att.get("schema") != SCHEMA:
        raise ValueError("measurement_path_invariance_attestation schema 须 %s" % SCHEMA)
    if att.get("decision") != "D81":
        raise ValueError("attestation decision 须 D81")
    if att.get("base_commit") != epoch:
        raise ValueError("attestation base_commit 与 epoch 不符")
    if att.get("head_commit") != head:
        raise ValueError("attestation head_commit 与 HEAD 不符")
    if att.get("anchor") != ANCHOR:
        raise ValueError("attestation anchor 须 %r" % ANCHOR)
    run_py = att.get("attested_run_path_file")
    if run_py != ATTESTED_RUN_PATH_FILE:
        raise ValueError("attested_run_path_file 须 %s" % ATTESTED_RUN_PATH_FILE)
    if PROFILER_HELPER not in (att.get("post_measurement_allowlist") or []):
        raise ValueError("post_measurement_allowlist 须含 profiler helper %s" % PROFILER_HELPER)
    # 除 run.py 外，其他测量 run-path 文件必须零变化
    rp_changed = _run_path_files_changed(changed, run_path_globs)
    offenders = [f for f in rp_changed if f != run_py]
    if offenders:
        raise ValueError("测量 run-path 文件（run.py 之外）在 %s..HEAD 被改：%s"
                         % (str(epoch)[:8], offenders))
    # run.py 若变更：prefix（file-start..锚点行）old==new==attestation.prefix_sha256（绑定 old/new）
    if run_py in rp_changed:
        old_prefix = _prefix_through_anchor(read_file_at(epoch, run_py))
        new_prefix = _prefix_through_anchor(read_file_at(head, run_py))
        old_sha, new_sha = _sha(old_prefix), _sha(new_prefix)
        if old_sha != new_sha:
            raise ValueError("run.py 锚点前缀 old(%s)≠new(%s)——D81 变更越过锚点侵入测量路径"
                             % (old_sha[:8], new_sha[:8]))
        if att.get("prefix_sha256_base") != old_sha or att.get("prefix_sha256_head") != new_sha:
            raise ValueError("attestation prefix_sha256 与实际 run.py 前缀不符")
    # profiler policy SHA 绑定（独立冻结 policy）
    pp = att.get("profiler_policy") or {}
    p = os.path.join(str(repo_root), pp.get("path", ""))
    if not pp.get("path") or not os.path.isfile(p) or _sha(open(p, "rb").read()) != pp.get("sha256"):
        raise ValueError("attestation profiler_policy 证据缺失或 SHA 不符")
    return {"attested": True, "equivalence_kind": EQUIVALENCE_KIND,
            "prefix_sha256": att.get("prefix_sha256_base"),
            "run_path_files_changed": rp_changed, "profiler_policy_sha256": pp.get("sha256")}
