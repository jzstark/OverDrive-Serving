"""run 收尾汇总的独立短生命周期进程入口（D11 裁决点 4/5）。

只读**已写盘**的 events（JSONL / parquet），算 aggregate / artifacts / observability_coverage /
cache_summary，合并父进程传入的 base summary，写 ``run_summary.json``。**不接触 GPU、不重跑实验**。

父进程（``run.py``）把本步放进独立进程：若它发生 C 级信号崩溃（段错误/abort），父进程**只重试本步
对已有 events.parquet 的汇总**，不重跑昂贵的 GPU 实验（见 ``run._finalize_with_retry``）。
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

# aggregate（pyarrow）只在父收尾路径内导入；summarize 子进程只依赖 eventio/movement 的纯 Python
# 汇总路径，避免加载 native-backed 表处理状态。见 finalize() 与 _summarize_main()。


def _maybe_inject_fault(run_dir):
    """测试钩子（D11 验收⑤）：``AVH_FINALIZE_FAULT=N`` 时，本步头 N 次调用以 C 级信号自杀，
    模拟 flaky 收尾崩溃，用于验证父进程只重试汇总、不重跑 GPU。计数落 run_dir 内的标记文件。"""
    n = int(os.environ.get("AVH_FINALIZE_FAULT", "0"))
    if not n:
        return
    marker = Path(run_dir) / "_finalize_fault_count"
    done = int(marker.read_text()) if marker.exists() else 0
    if done < n:
        marker.write_text(str(done + 1))
        os.kill(os.getpid(), signal.SIGABRT)


_SUMMARIZE_OUT = "_summarize_out.json"


def _summarize_main(run_dir):
    """summarize 子进程入口：流式读 JSONL，算 coverage/cache 并写临时摘要。

    不读 ``events.parquet``、不 import pandas/pyarrow：D78 仅隔离了父进程的 native
    堆状态，seq118 证明子进程内的 parquet→pandas 仍会触发相同的 flaky C 级损坏。
    """
    from .eventio import iter_jsonl_events
    from .movement import summarize_event_rows
    run_dir = Path(run_dir)
    coverage, cache = summarize_event_rows(iter_jsonl_events(run_dir))
    out = {"observability_coverage": coverage, "cache_summary": cache}
    (run_dir / _SUMMARIZE_OUT).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def _summarize_in_subprocess(run_dir, max_signal_retries=2):
    """在【全新 fresh 子进程】流式跑 coverage+cache——D78/D79：与父进程
    前序 load_jsonl/aggregate 的 C 级堆状态隔离，根治 D11 记录的"全局堆损坏在另一函数以伪 TypeError
    崩溃"（seq116：observability_coverage 的 dict 被损坏成 'type' object is not subscriptable）。
    子进程若 C 级信号崩溃，仅重试本收尾（读已写 parquet，幂等），非信号退出不重试。"""
    run_dir = Path(run_dir)
    out = run_dir / _SUMMARIZE_OUT
    for attempt in range(max_signal_retries + 1):
        if out.exists():
            out.unlink()
        r = subprocess.run([sys.executable, "-m", "avh.finalize", "--summarize", str(run_dir)])
        if r.returncode == 0 and out.exists():
            res = json.loads(out.read_text(encoding="utf-8"))
            out.unlink()
            return res["observability_coverage"], res["cache_summary"]
        if r.returncode >= 0:   # 非信号退出（真错误）→ 不重试
            raise RuntimeError("finalize summarize 子进程失败（非信号退出码 %d）: %s"
                               % (r.returncode, run_dir))
        print("[finalize-summarize-retry] %s：summarize 子进程被信号 %d 杀（flaky C 崩溃），重试 %d/%d"
              % (run_dir.name, -r.returncode, attempt + 1, max_signal_retries), file=sys.stderr, flush=True)
    raise RuntimeError("finalize summarize 子进程反复信号崩溃，超过重试上限: %s" % run_dir)


def finalize(run_dir, base):
    """把 base summary 补齐 aggregate/artifacts/coverage/cache 并写 run_summary.json。

    D78/D79：coverage+cache 放**独立 fresh 子进程**并流式读 JSONL；父进程的
    load_jsonl_events（百万 dict）+ aggregate_run（pyarrow write）与子进程隔离，子进程也不再
    载入 parquet/pandas，避免 seq118 所示的 native 堆损坏。"""
    from .aggregate import aggregate_run, load_jsonl_events, verify_artifacts

    run_dir = Path(run_dir)
    rows = load_jsonl_events(run_dir)
    base["aggregate"] = aggregate_run(run_dir)        # 先聚合，生成 events.parquet
    base["artifacts"] = verify_artifacts(run_dir, rows)
    del rows                                          # 释放百万 JSONL dict，再进 summarize
    cov, cache = _summarize_in_subprocess(run_dir)    # fresh 子进程流式算 coverage+cache
    base["observability_coverage"] = cov
    base["cache_summary"] = cache
    (run_dir / "run_summary.json").write_text(
        json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    return base


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--summarize":
        _summarize_main(argv[1])
        return 0
    run_dir, base_path = argv[0], argv[1]
    _maybe_inject_fault(run_dir)
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    finalize(run_dir, base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
