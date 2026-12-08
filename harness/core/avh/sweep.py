"""并发扫描（DECISIONS D5 裁决三 / M1b）：同一 saturate base manifest 扫多个
``max_outstanding``，产出 completion-rate vs concurrency 曲线与饱和平台。

D5 的证据边界在这里落地：

- **completion-rate**（``n_completed / T_measure``，与 deadline 无关）是**容量指标**，
  曲线与饱和平台都读它。
- saturate 的 ``goodput@D`` / ``attainment@D`` 强依赖 ``max_outstanding``，只作**诊断列**，
  不选优、不与 ``fixed_rate`` / ``schedule`` 的 deadline 数字混比。

backend 容量比较（HF/vLLM/SGLang）用**相同的预注册档位**跑各自的 sweep，结论引用曲线与
平台，不展示各 backend 各自最有利的单点。
"""

import glob
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import manifest as manifest_mod
from . import metrics


def _row_from_run(run_dir, summary):
    df = metrics.load_events(run_dir)
    ft = metrics.frame_table(df)
    window = {k: summary[k] for k in ("t_measure_start_ns", "t_measure_end_ns")}
    h = metrics.headline(ft, window)
    t = h["t_measure_s"]

    def p50(name):
        p = metrics.percentiles(metrics.durations(ft, window, name))
        return None if p["p50"] is None else round(p["p50"] / 1e6, 3)

    return {
        "max_outstanding": summary["arrival"]["max_outstanding"],
        "run_id": summary["run_id"],
        "run_dir": str(run_dir),
        # 容量指标（与 D 无关）
        "completion_rate_fps": round(h["n_completed"] / t, 4) if t else None,
        "n_completed": h["n_completed"],
        "service_p50_ms": p50("service_time"),
        "queue_p50_ms": p50("queue_delay"),
        "e2e_p50_ms": p50("e2e_latency"),
        # 仅诊断（D5：强依赖 max_outstanding，不作 deadline headline）
        "goodput_at_d_fps_diag": round(h["goodput_fps"], 4) if h["goodput_fps"] is not None else None,
        "attainment_at_d_diag": round(h["attainment"], 4) if h["attainment"] is not None else None,
        "gpu_idle_ratio": metrics.gpu_idle_ratio(df, window),
        "headline_valid": bool(summary["aggregate"]["headline_valid"] and summary["artifacts"]["ok"]),
    }


def plateau(rows, tol=0.02):
    """饱和点 = completion-rate 达到峰值 tol 容差内的**最小** max_outstanding。"""
    rates = [(r["max_outstanding"], r["completion_rate_fps"])
             for r in rows if r["completion_rate_fps"] is not None]
    if not rates:
        return None
    peak = max(rate for _, rate in rates)
    for mo, rate in sorted(rates):
        if rate >= peak * (1 - tol):
            return {"saturation_max_outstanding": mo,
                    "plateau_completion_rate_fps": peak, "tol": tol}
    return None


def run_sweep(manifest_path, runs_root="runs", repo_root=".", tag=None, retries=2):
    """对 ``sweep.max_outstanding`` 逐档跑 saturate run 并聚合成曲线。

    D11 裁决点 3：**每个档位一个独立子进程**（`avh run --max-outstanding`），单档失败不拖垮
    整条 sweep；有界重试。聚合走 ``sweep_from_run_dirs``（离线读各档 run_summary）。
    """
    m = manifest_mod.load(manifest_path)
    sweep = m.get("sweep")
    if not sweep or "max_outstanding" not in sweep:
        raise ValueError("sweep manifest 需要 sweep.max_outstanding 列表")
    if m["arrival"].get("policy") != "saturate":
        raise ValueError("并发扫描要求 arrival.policy=saturate（容量语义，见 DECISIONS D5）")
    values = list(sweep["max_outstanding"])
    tag = tag or (m["tags"][0] if m["tags"] else m["workload"])

    run_dirs = [_run_one_mo(manifest_path, mo, runs_root, repo_root,
                            "%s_mo%d" % (tag, mo), retries) for mo in values]
    result = sweep_from_run_dirs(run_dirs, tag=tag, backend=m["execution"].get("backend"),
                                 workload=m["workload"])
    out_dir = Path(runs_root) / ("sweep_%s_%s" % (tag, datetime.now().strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sweep_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir, result


def _run_one_mo(manifest_path, mo, runs_root, repo_root, tag, retries):
    """单档独立子进程 + 有界重试（D11 裁决点 3：单档崩溃不拖垮整条 sweep）。

    每档 fresh 进程隔离；`avh run` 内部已对收尾信号崩溃自我重试（不重跑 GPU），故这里的重试
    只应对整档进程未产出 run_summary 的少见情况。找该 tag 最新的、带 run_summary 的 run 目录。
    """
    for attempt in range(retries + 1):
        subprocess.run([sys.executable, "-m", "avh.cli", "run", str(manifest_path),
                        "--max-outstanding", str(mo), "--tag", tag,
                        "--runs-root", str(runs_root), "--repo-root", str(repo_root)],
                       cwd=repo_root)
        good = [d for d in sorted(glob.glob(os.path.join(str(runs_root), "*_" + tag)))
                if d.endswith(tag) and os.path.isfile(os.path.join(d, "run_summary.json"))]
        if good:
            return good[-1]
        print("[sweep-retry] 档位 %s 第 %d/%d 次未产出 run_summary，重试"
              % (tag, attempt + 1, retries), file=sys.stderr, flush=True)
    raise RuntimeError("sweep 档位 %s 在 %d 次尝试后仍失败" % (tag, retries + 1))


def sweep_from_run_dirs(run_dirs, tag="sweep", backend=None, workload=None):
    """把「每档独立进程跑出」的一组 run 目录聚合成与 run_sweep 同形的曲线。

    当 sweep 需要把每档隔离在独立进程（规避 flaky C 级崩溃 + 单档重试）时用：各档由外部
    driver 逐个 `avh run --max-outstanding` 跑出，这里只做离线聚合，不再在本进程内起 run。
    """
    rows, fidelity = [], None
    for rd in run_dirs:
        rd = Path(rd)
        summary = json.loads((rd / "run_summary.json").read_text())
        rows.append(_row_from_run(rd, summary))
        fidelity = fidelity or summary.get("fidelity")
    rows.sort(key=lambda r: r["max_outstanding"])
    return {
        "kind": "concurrency_sweep", "tag": tag,
        "when": datetime.now().isoformat(timespec="seconds"),
        "backend": backend, "workload": workload,
        "max_outstanding_values": [r["max_outstanding"] for r in rows],
        "saturation": plateau(rows), "fidelity": fidelity, "rows": rows,
    }


def format_sweep(result):
    """把 sweep 结果渲染成首屏曲线表（供 CLI 打印，与 D5 证据边界一致）。"""
    lines = []
    lines.append("sweep      : %s   backend=%s   workload=%s"
                 % (result["tag"], result.get("backend"), result.get("workload")))
    lines.append("档位        : max_outstanding = %s"
                 % result["max_outstanding_values"])
    lines.append("")
    header = ("%-4s %14s %10s %10s %10s %10s %16s %10s"
              % ("mo", "完成速率(fps)", "svc_p50", "queue_p50", "e2e_p50",
                 "gpu_idle", "goodput@D(诊断)", "valid"))
    lines.append(header)
    lines.append("-" * len(header))
    for r in result["rows"]:
        idle = r["gpu_idle_ratio"]
        lines.append("%-4d %14.4f %10s %10s %10s %10s %16s %10s" % (
            r["max_outstanding"],
            r["completion_rate_fps"] if r["completion_rate_fps"] is not None else float("nan"),
            _fmt(r["service_p50_ms"]), _fmt(r["queue_p50_ms"]), _fmt(r["e2e_p50_ms"]),
            ("%.3f" % idle) if idle is not None else "n/a",
            _fmt(r["goodput_at_d_fps_diag"]),
            "ok" if r["headline_valid"] else "INVALID"))
    lines.append("")
    sat = result["saturation"]
    if sat:
        lines.append("饱和平台   : 完成速率在 max_outstanding=%d 处达到平台 %.4f fps（±%.0f%%）"
                     % (sat["saturation_max_outstanding"], sat["plateau_completion_rate_fps"],
                        sat["tol"] * 100))
    fid = result.get("fidelity")
    if fid and not fid.get("qualified"):
        ex = fid.get("exceedance", {})
        lines.append("fidelity   : ⚠ 本 sweep 的 serving 配置 fidelity_qualified=FALSE"
                     "（config=%s，%s=%s 超 %s，D10）" % (
                         fid.get("config", "-"), ex.get("metric"), ex.get("value"), ex.get("limit")))
        lines.append("             此配置的完成速率/延迟可用作系统数字，但**精度不可用**，")
        lines.append("             不得与保真配置的精度结论混用，也不得据此声称质量等价。")
    elif fid:
        lines.append("fidelity   : qualified=True（config=%s）" % fid.get("config", "-"))
    lines.append("")
    lines.append("⚠ 容量结论只引用**完成速率**曲线与平台（与 D 无关）。goodput@D 列为诊断，")
    lines.append("  强依赖 max_outstanding，不得作 deadline headline，不得与 fixed_rate/schedule")
    lines.append("  比较，也不得跨 backend 选各自最有利单点。见 DECISIONS D5。")
    return "\n".join(lines)


def _fmt(x):
    return "n/a" if x is None else ("%.3f" % x)
