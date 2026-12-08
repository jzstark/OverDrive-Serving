"""环境快照（spec §6）。

不同快照的 run 默认不可直接聚合，因此这里宁可多记。
"""

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

from avh_sdk import clock

#: 会影响数值结果或调度行为的环境变量，全部入档
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING", "PYTORCH_CUDA_ALLOC_CONF",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "HF_HOME", "TRANSFORMERS_OFFLINE",
            "TOKENIZERS_PARALLELISM", "LD_LIBRARY_PATH", "CONDA_PREFIX")


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                              check=False).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _git(repo, *args):
    return _run(["git", "-C", str(repo), *args])


def patch_hashes(repo):
    """``patches/<workload>/`` 下每个 patch 的内容 hash——上游改动也是环境的一部分。"""
    root = Path(repo) / "patches"
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.patch"))
    }


def snapshot(repo_root=".", extra=None):
    repo_root = Path(repo_root).resolve()
    snap = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "cmdline": sys.argv,
        "cwd": os.getcwd(),
        "clock": clock.clock_info(),
        "git_sha": _git(repo_root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "patch_hashes": patch_hashes(repo_root),
        "pip_freeze": (_run([sys.executable, "-m", "pip", "freeze"]) or "").splitlines(),
        "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,"
                            "clocks.applications.graphics,persistence_mode",
                            "--format=csv,noheader"]),
        "nvcc": _run(["nvcc", "--version"]),
        "env": {k: os.environ.get(k) for k in ENV_KEYS if k in os.environ},
    }
    if extra:
        snap.update(extra)
    return snap
