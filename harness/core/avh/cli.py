"""``avh`` 命令行（playbook §即时判读工具）。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml



def _print_fidelity(fid):
    """D10：serving 配置的保真资格。与 HEADLINE 正交——一个 run 可 HEADLINE VALID（系统数字
    可用）却 fidelity_qualified=false（输出漂移超原阈值，精度结论不可用、不得混用）。"""
    if not fid:
        return
    if fid.get("qualified"):
        print("fidelity   : qualified=True   (config=%s)" % fid.get("config", "-"))
        return
    ex = fid.get("exceedance", {})
    print("fidelity   : ⚠ qualified=False  (config=%s)" % fid.get("config", "-"))
    if ex:
        print("             %s=%s 超原阈值 %s（D10：不放宽；此配置的 run/表/图须标 fidelity_qualified=false，"
              % (ex.get("metric"), ex.get("value"), ex.get("limit")))
        print("             不得与保真配置的精度结论混用，也不得据此声称质量等价）")


def _report(run_dir, deadline_ms=None):
    from . import metrics

    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "run_summary.json").read_text())
    df = metrics.load_events(run_dir)
    ft = metrics.frame_table(df)
    window = {k: summary[k] for k in ("t_measure_start_ns", "t_measure_end_ns")}
    d_ns = int(deadline_ms * 1e6) if deadline_ms else None

    h = metrics.headline(ft, window, deadline_ns=d_ns)
    sn = metrics.sanity(df, ft, window)
    agg, art = summary["aggregate"], summary["artifacts"]
    valid = sn["headline_valid"] and agg["headline_valid"] and art["ok"]

    arrival = summary.get("arrival", {})
    policy = arrival.get("policy")
    # saturate 的到达由完成事件闭环驱动，goodput@D 强烈依赖 max_outstanding。
    # 容量结论引用完成速率；deadline headline 只来自 fixed_rate / schedule（D5）。
    sat = policy == "saturate"
    mark = "  ⚠ 见下方注" if sat else ""

    print("run        : %s" % summary["run_id"])
    print("arrival    : %s%s" % (policy, "  max_outstanding=%s" % arrival.get("max_outstanding")
                                 if arrival.get("max_outstanding") is not None else ""))
    print("window     : %.3f s   offered=%d  scheduled=%d"
          % (h["t_measure_s"], h["n_offered"], h["n_scheduled"]))
    print("deadline   : %s" % ("%.0f ms" % (h["deadline_ns"] / 1e6) if h["deadline_ns"]
                               else "per-frame (manifest)"))
    print()
    print("完成速率   : %.3f fps        <- n_completed/T_measure，与 D 无关"
          % (h["n_completed"] / h["t_measure_s"] if h["t_measure_s"] else float("nan")))
    print("goodput@D  : %.3f fps        <- frames/s%s" % (h["goodput_fps"], mark))
    print("attainment@D: %.1f %%          <- 占 N_offered%s" % (h["attainment"] * 100, mark))
    print("drop_rate  : %.1f %%    cancel_rate: %.1f %%    realized_offer: %.3f fps"
          % (h["drop_rate"] * 100, h["cancel_rate"] * 100, h["realized_offer_rate_fps"]))
    print()
    print("lifecycle  : completed=%d  on_time=%d  dropped=%d  cancelled=%d"
          % (h["n_completed"], h["n_on_time"], h["n_dropped"], h["n_cancelled"]))
    print()
    print("%-16s %10s %10s %10s" % ("latency (ms)", "p50", "p90", "p99"))
    for name in ("offer_lag", "admission_delay", "queue_delay", "service_time",
                 "ttfa", "e2e_latency"):
        s = metrics.durations(ft, window, name)
        p = metrics.percentiles(s)
        if p["p50"] is None:
            continue
        print("%-16s %10.2f %10.2f %10.2f"
              % (name, p["p50"] / 1e6, p["p90"] / 1e6, p["p99"] / 1e6))
    print()
    idle = metrics.gpu_idle_ratio(df, window)
    ratio, info = metrics.exploitable_bubble_ratio(df, ft, window)
    print("gpu_idle_ratio          : %s" % ("%.3f" % idle if idle is not None else "n/a"))
    print("exploitable_bubble_ratio: %s"
          % ("%.3f" % ratio if ratio is not None else "unavailable —— " +
             info.get("refused", "没有可归因的 GPU stage")))
    print("  (stage-ready coverage = %.3f)" % info["coverage"])
    print()
    print("sanity     : event_loss=%d  replay_not_ready=%d  无终止态帧=%d  artifact=%s"
          % (agg["event_loss"], sn["replay_not_ready_in_window"],
             sn["frames_without_terminal_state"],
             "ok" if art["ok"] else "missing=%d corrupt=%d"
             % (len(art["missing"]), len(art["corrupt"]))))
    print("HEADLINE   : %s" % ("VALID" if valid else "INVALID —— 此 run 的 latency/goodput 不得进论文"))
    _print_fidelity(summary.get("fidelity"))
    if sat:
        print()
        print("⚠ saturate run：goodput@D / attainment@D 强烈依赖 max_outstanding")
        print("  这些值只作诊断，不得作为真实负载的 deadline headline，也不得与 fixed_rate /")
        print("  schedule 的 deadline 数字直接比较。本 run 的容量数字是上面的完成速率。")
        print("  backend 容量比较须扫描 max_outstanding 并报告完成速率曲线。见 DECISIONS D5。")
    return 0 if valid else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="avh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="按 manifest 执行一次 run")
    p.add_argument("manifest")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--tag")
    # 单档覆盖：把 sweep 拆成每档一个独立进程时用（隔离 flaky C 级崩溃 + 重试）。
    p.add_argument("--max-outstanding", type=int)

    p = sub.add_parser("report", help="打印一个 run 的首屏判读")
    p.add_argument("run_dir")
    p.add_argument("--deadline-ms", type=float)

    p = sub.add_parser("sweep", help="并发扫描：同一 saturate manifest 扫多个 max_outstanding")
    p.add_argument("manifest")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--tag")

    p = sub.add_parser("analyze", help="M2 离线指标与两层 what-if（不重跑 workload）")
    p.add_argument("run_dir")
    p.add_argument("--output", help="写 JSON 到该路径（默认 stdout）")

    p = sub.add_parser("diff-outputs", help="比较两个 run 的 L3 原始输出")
    p.add_argument("left")
    p.add_argument("right")

    p = sub.add_parser("stale-output", help="C7：以第 N-k 帧最终输出替换当前输出的诊断")
    p.add_argument("run_dir")
    p.add_argument("--lag", type=int, required=True)

    p = sub.add_parser("perturb", help="比较 production 与 microscope 的 L0 扰动")
    p.add_argument("production")
    p.add_argument("microscope")

    p = sub.add_parser("fig", help="生成无额外依赖的 M2 SVG 草图")
    p.add_argument("kind", choices=("breakdown", "timeline", "similarity"))
    p.add_argument("run_dir")
    p.add_argument("--output", required=True)

    p = sub.add_parser("data", help="M6-readiness ③：数据盘点 + split ledger + 三级用途台账（§6）")
    dp = p.add_subparsers(dest="data_cmd", required=True)
    db = dp.add_parser("build", help="只读盘点：生成 inventory + 四 workload split ledger")
    db.add_argument("--repo-root", default=".")
    db.add_argument("--output-dir", default="manifests")
    dv = dp.add_parser("verify", help="校验一个 split ledger 自洽")
    dv.add_argument("ledger_file")
    da = dp.add_parser("simlingo-audit", help="B1：生成 SimLingo never-observed route 审计工件（只读）")
    da.add_argument("--repo-root", default=".")
    da.add_argument("--output", default="manifests/m6_simlingo_route_audit.yaml")
    ia = dp.add_parser("impromptu-audit", help="A1：生成 Impromptu never-observed scene 审计工件（只读）")
    ia.add_argument("--repo-root", default=".")
    ia.add_argument("--output", default="manifests/m6_impromptu_scene_audit.yaml")

    p = sub.add_parser("campaign", help="M6 campaign control plane（D61 ③）")
    cp = p.add_subparsers(dest="campaign_cmd", required=True)
    cs = cp.add_parser("prepare-splits", help="构建/校验四 workload 绑定 split 的 canonical 子流（一次冻结）")
    cs.add_argument("--repo-root", default=".")
    cm = cp.add_parser("materialize", help="把冻结 order 物化为完整 run manifests（explicit cell registry）")
    cm.add_argument("--repo-root", default=".")
    cm.add_argument("--dry-run", action="store_true", help="纯内存物化+校验，零写入，输出摘要")
    cm.add_argument("--output", help="写 manifests + manifest-index 到该目录（非 dry-run）")
    cm.add_argument("--formal", action="store_true", help="formal：要求 frozen:true + matrix/order/lock SHA 一致")
    cm.add_argument("--json", action="store_true")
    cl = cp.add_parser("liveness-materialize", help="D68：物化 observed-only HF/sat2 长程 supervisor 验证（非 formal）")
    cl.add_argument("--repo-root", default=".")
    cl.add_argument("--stream-dir", required=True)
    cl.add_argument("--output", required=True)
    cl.add_argument("--decision", default="D68", choices=("D68", "D69"))
    cl.add_argument("--max-outstanding", type=int, default=2, choices=(1, 2))
    for name, helptext in (("run-next", "驱动下一个 campaign_seq（真实 executor，fresh process/container）"),
                           ("resume", "从 receipts 续跑直到 done/stopped（真实 executor）")):
        rp = cp.add_parser(name, help=helptext)
        rp.add_argument("campaign_dir")
        rp.add_argument("--repo-root", default=".")
        rp.add_argument("--runs-root", required=True, help="run 产物根（用短路径避免 AF_UNIX 超长）")
        rp.add_argument("--shadow", action="store_true",
                        help="仅允许 observed split；用于非 formal 的诊断/连通性 campaign")
    cst = cp.add_parser("status", help="只读汇总 campaign 进度（读 receipts，不修改）")
    cst.add_argument("campaign_dir")
    cst.add_argument("--json", action="store_true")
    crf = cp.add_parser("recover-finalize",
                        help="D77：把一个测量已完整、finalize 被外部中断的 orphan run 收尾并写为当前 seq 结果（只调 avh.finalize，不消费 test）")
    crf.add_argument("campaign_dir")
    crf.add_argument("orphan_run_dir")
    crf.add_argument("--repo-root", default=".")
    cpf = cp.add_parser("preflight", help="runtime env 快照 + GPU/磁盘 preflight（默认 final v2，只验证不改 GPU）")
    cpf.add_argument("--repo-root", default=".")
    cpf.add_argument("--write", help="把 preflight 证据写到该 JSON 路径")
    cpf.add_argument("--preliminary", action="store_true", help="用 preliminary v1（free>0），非 formal gate")
    cpf.add_argument("--compare-lock", help="与该 readiness lock 冻结的 preflight identity 逐项比较")
    cpf.add_argument("--json", action="store_true")

    p = sub.add_parser("order", help="M6-readiness ②：生成/校验预冻结执行顺序文件（§7）")
    op = p.add_subparsers(dest="order_cmd", required=True)
    ob = op.add_parser("build", help="从 run matrix 确定性生成执行顺序文件（seed 20260810）")
    ob.add_argument("--matrix", default="manifests/m6_run_matrix.yaml")
    ob.add_argument("--output", default="manifests/m6_execution_order.yaml")
    ob.add_argument("--repo-root", default=".")
    ov = op.add_parser("verify", help="校验执行顺序文件 content_sha256 自洽")
    ov.add_argument("order_file")

    p = sub.add_parser("ready", help="M6-formal 解锁前的 fail-closed 就绪检查（七类，见 §9.8）")
    p.add_argument("workload", choices=("impromptu", "simlingo", "safeauto", "minddrive"))
    p.add_argument("--lock", default="manifests/m6_readiness_lock.yaml",
                   help="readiness lock（枚举 §9 工件 + 冻结 SHA-256）；缺失即 fail-closed")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--json", action="store_true", help="输出机器可读 JSON")

    p = sub.add_parser("stream", help="构建或校验文件帧流")
    sp = p.add_subparsers(dest="stream_cmd", required=True)
    build = sp.add_parser("build", help="构建 workload 的帧流")
    build.add_argument("workload", choices=("impromptu", "simlingo", "safeauto"))
    build.add_argument("--variant", required=True,
                       choices=("mini", "full", "sweeps", "adapter_golden", "offline_eval"))
    build.add_argument("--output-root", default="~/overdrive_data/streams")
    build.add_argument("--source-json")
    build.add_argument("--nuscenes-root")
    build.add_argument("--simlingo-source-root")
    build.add_argument("--simlingo-route")
    build.add_argument("--safeauto-upstream-root")
    build.add_argument("--safeauto-extraction-path")
    build.add_argument("--safeauto-sample-ids", help="逗号分隔的 clip-level golden IDs；不构成 temporal subset")
    validate = sp.add_parser("validate", help="校验 stream.yaml 与 manifest.parquet")
    validate.add_argument("stream_dir")
    validate.add_argument("--skip-file-check", action="store_true")
    subset = sp.add_parser("subset", help="派生短 feasibility-only 连续子流")
    subset.add_argument("source_dir")
    subset.add_argument("output_dir")
    subset.add_argument("--n-frames", type=int, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "run":
        from . import manifest as manifest_mod
        from .run import execute

        m = manifest_mod.load(args.manifest)
        if args.max_outstanding is not None:
            m["arrival"]["max_outstanding"] = args.max_outstanding
            m.pop("sweep", None)
        run_dir, _ = execute(m, args.runs_root, args.repo_root, args.tag)
        print(run_dir)
        return 0
    if args.cmd == "sweep":
        from .sweep import format_sweep, run_sweep

        out_dir, result = run_sweep(args.manifest,
                                    args.runs_root, args.repo_root, args.tag)
        print(format_sweep(result))
        print("\n写入 %s" % (out_dir / "sweep_summary.json"))
        return 0
    if args.cmd == "analyze":
        from . import analysis

        result = analysis.run_metrics(args.run_dir)
        result["analytical_upper_bound"] = analysis.analytical_upper_bound(args.run_dir)
        text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0
    if args.cmd == "diff-outputs":
        from . import analysis

        print(json.dumps(analysis.diff_outputs(args.left, args.right), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "stale-output":
        from . import analysis

        print(json.dumps(analysis.stale_output_delta(args.run_dir, args.lag), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "perturb":
        from . import analysis

        prod, micro = analysis.run_metrics(args.production), analysis.run_metrics(args.microscope)
        out = {"production": str(args.production), "microscope": str(args.microscope),
               "service_p50_ratio_micro_over_prod": (
                   micro["latency_ns"]["service_time"]["p50"] / prod["latency_ns"]["service_time"]["p50"]
                   if prod["latency_ns"]["service_time"]["p50"] else None),
               "note": "仅比较 L0 观测扰动；microscope 不产生论文 latency/goodput 数字。"}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "fig":
        from . import analysis, figures

        if args.kind == "similarity":
            analysis.require_source_time(args.run_dir, "similarity/F3 figure")
        result = analysis.run_metrics(args.run_dir)
        if args.kind == "breakdown":
            figures.breakdown(args.output, result["stage_breakdown"])
        elif args.kind == "timeline":
            figures.timeline(args.output, result["gpu_idle_ratio"], result["exploitable_bubble"])
        else:
            figures.similarity(args.output, result["similarity"])
        print(args.output)
        return 0
    if args.cmd == "campaign":
        from . import campaign as camp

        if args.campaign_cmd == "prepare-splits":
            results = camp.prepare_bound_splits(args.repo_root)
            allok = True
            for r in results:
                allok = allok and r["ok"]
                es = r["exact_set"]
                print("%-10s %-5s [%s] n_frames=%d scenes=%d/%d missing=%s extra=%s hash=%s%s"
                      % (r["workload"], r["split"], r["mode"], r["n_frames"], es["count"],
                         es["expected"], es["missing"], es["extra"], r["stream_hash"][:12],
                         "" if r.get("mode") != "verified_existing"
                         else ("  ledger_hash_match=%s" % r["stream_hash_matches_ledger"])))
            print("ALL EXACT-SET OK: %s" % allok)
            return 0 if allok else 1
        if args.campaign_cmd in ("run-next", "resume"):
            from . import launcher as lch
            from . import preflight as pf

            run_fn = lch.make_run_fn(lch.default_executor, repo_root=args.repo_root,
                                     runs_root=args.runs_root, shadow=bool(args.shadow),
                                     gpu_check=lambda: pf.gpu_status()["locked"],
                                     cleanup_check=lch.default_cleanup_check)
            once = camp.run_next(args.campaign_dir, run_fn, repo_root=args.repo_root)
            print(json.dumps(once, ensure_ascii=False))

            def _bad(o):   # D64 #6：terminal hard failure / stopped 必须 exit 1
                return o.get("action") == "stopped" or (o.get("terminal") and o.get("outcome") != "success")
            if args.campaign_cmd == "run-next":
                return 1 if _bad(once) else 0
            while once.get("action") == "ran" and not _bad(once):
                once = camp.run_next(args.campaign_dir, run_fn, repo_root=args.repo_root)
                print(json.dumps(once, ensure_ascii=False))
            return 0 if once.get("action") == "done" else 1
        if args.campaign_cmd == "materialize":
            if args.dry_run and args.output:
                raise SystemExit("--dry-run 与 --output 互斥")
            index, _ = camp.materialize_campaign(args.repo_root, formal=args.formal,
                                                 output_dir=None if args.dry_run else args.output)
            if args.json:
                print(json.dumps(index, ensure_ascii=False, indent=2))
            else:
                mode = "dry-run (zero writes)" if args.dry_run else ("wrote %s" % args.output)
                print("materialize %s: n_runs=%d  index_sha=%s"
                      % (mode, index["n_runs"], index["index_sha256"][:16]))
                from collections import Counter
                by_cell = Counter(r["cell_id"] for r in index["runs"])
                for cell, n in sorted(by_cell.items()):
                    print("  %-48s %d runs" % (cell, n))
            return 0
        if args.campaign_cmd == "liveness-materialize":
            index = camp.materialize_observed_liveness(args.repo_root, args.output,
                                                        args.stream_dir, args.decision,
                                                        args.max_outstanding)
            print("%s liveness materialized: sat%d n_runs=%d n_frames=%d index_sha=%s" %
                  (args.decision, args.max_outstanding, index["n_runs"], index["n_frames"],
                   index["index_sha256"][:16]))
            return 0
        if args.campaign_cmd == "preflight":
            from . import preflight as pf

            ev = pf.preflight(args.repo_root) if args.preliminary else pf.final_preflight(args.repo_root)
            if args.compare_lock:   # 与冻结 preflight identity 逐项比较
                lock = yaml.safe_load(open(args.compare_lock, encoding="utf-8"))
                frel = (lock.get("campaign_readiness") or {}).get("preflight", {}).get("path")
                frozen = json.loads((Path(args.repo_root) / frel).read_text()) if frel else {}
                # 比较**环境**身份（pip/torch/容器镜像）；repo 代码身份由冻结树本身绑定
                # （env snapshot git_sha + 各工件 SHA），不在此逐 HEAD 比较（两阶段冻结后 HEAD 必变）。
                drift = []
                for rid, cur in ev["runtimes"].items():
                    fz = (frozen.get("runtimes") or {}).get(rid, {})
                    for k in ("pip_freeze_sha256", "container_image_id", "torch_cuda"):
                        if k in cur and k in fz and cur[k] != fz[k]:
                            drift.append("%s.%s: now=%s frozen=%s" % (rid, k, str(cur[k])[:12], str(fz[k])[:12]))
                ev["identity_drift"] = drift
                ev["overall_pass"] = ev["overall_pass"] and not drift
            if args.write:
                Path(args.write).write_text(json.dumps(ev, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
            if args.json:
                print(json.dumps(ev, ensure_ascii=False, indent=2))
            else:
                g = ev["gpu"]
                print("GPU        : persistence=%s clock=%sMHz (need %s) locked=%s"
                      % (g["persistence_enabled"], g.get("graphics_clock_mhz"),
                         g["required_clock_mhz"], g["locked"]))
                if not g["locked"]:
                    print("  未锁 → 用户执行: %s" % " ; ".join(ev["gpu_lock_commands"]))
                for rid, r in ev["runtimes"].items():
                    print("runtime    : %-22s available=%s %s"
                          % (rid, r.get("available"), r.get("reason") or r.get("torch_cuda") or ""))
                d = ev["disk"]
                if d.get("gate") == "campaign_peak_headroom_v1":   # final v2
                    print("disk       : gate=%s free=%dGB need=%dGB ok=%s"
                          % (d["gate"], d.get("free_gb", 0),
                             (d.get("estimated_campaign_peak_gb", 0) + d.get("safety_margin_gb", 0)),
                             d.get("ok")))
                else:                                              # preliminary v1
                    print("disk       : budget=%dGB free=%dGB (D3, preliminary)"
                          % (d.get("budget_gb", 0), d.get("free_gb", 0)))
                if ev.get("identity_drift"):
                    print("identity   : ⚠ DRIFT %s" % ev["identity_drift"])
                print("PREFLIGHT  : %s" % ("PASS" if ev["overall_pass"] else "FAIL —— 不得启动 formal run"))
            return 0 if ev["overall_pass"] else 1
        if args.campaign_cmd == "status":
            st = camp.status(args.campaign_dir)
            if args.json:
                print(json.dumps(st, ensure_ascii=False, indent=2))
            else:
                print("campaign: %s" % args.campaign_dir)
                print("done %d/%d   carried_forward=%d   executed_current_epoch=%d   stopped_seqs=%s   next=%s"
                      % (st["done"], st["n_seqs"], st.get("carried_forward", 0),
                         st.get("executed_current_epoch", st["done"]), st["stopped_seqs"], st["next"]))
            return 0
        if args.campaign_cmd == "recover-finalize":
            with camp.CampaignLock(args.campaign_dir):
                out = camp.recover_finalize(args.campaign_dir, args.orphan_run_dir, args.repo_root)
            print(json.dumps(out, ensure_ascii=False))
            return 0 if out.get("outcome") == "success" else 1
    if args.cmd == "data":
        from . import data_ledger as dl

        if args.data_cmd == "build":
            out_dir = Path(args.output_dir)
            inv = dl.build_inventory(args.repo_root)
            dl.write_yaml(out_dir / "m6_data_inventory.yaml", inv)
            print("wrote %s" % (out_dir / "m6_data_inventory.yaml"))
            all_ok = True
            for wl in dl.WORKLOADS:
                ledger = dl.build_ledger(args.repo_root, wl)
                path = out_dir / ("m6_split_ledger_%s.yaml" % wl)
                dl.write_yaml(path, ledger)
                errors = dl.verify_ledger(ledger)
                all_ok = all_ok and not errors
                avail = ledger["non_overlap"]["available_splits"]
                print("  %-10s available=%s disjoint=%s pending=%s%s"
                      % (wl, avail, ledger["non_overlap"]["disjoint"], ledger["pending"],
                         "" if not errors else "  ⚠ " + "; ".join(errors)))
            print("all ledgers self-consistent: %s" % all_ok)
            return 0
        if args.data_cmd == "simlingo-audit":
            audit = dl.build_simlingo_route_audit(args.repo_root)
            dl.write_yaml(args.output, audit)
            print("wrote %s" % args.output)
            print("candidate=%d observed=%d never_observed=%d  scanned_files=%d"
                  % (audit["candidate"]["count"], audit["observed"]["count"],
                     audit["never_observed"]["count"], audit["scan"]["scanned_file_count"]))
            sel = audit["selected"]
            print("plan %s: cal=%d dev=%d test=%d reserved=%d (test sha=%s)"
                  % (sel["plan"], sel["calibration"]["count"], sel["dev"]["count"],
                     sel["test"]["count"], sel["reserved"]["count"], sel["test"]["sha256"][:16]))
            return 0
        if args.data_cmd == "impromptu-audit":
            audit = dl.build_impromptu_scene_audit(args.repo_root)
            dl.write_yaml(args.output, audit)
            print("wrote %s" % args.output)
            print("candidate=%d observed=%d never_observed(test)=%d (test sha=%s)"
                  % (audit["candidate"]["count"], audit["observed"]["count"],
                     audit["never_observed"]["count"], audit["selected"]["test"]["sha256"][:16]))
            return 0
        ledger = dl.load_ledger(args.ledger_file)
        errors = dl.verify_ledger(ledger)
        if errors:
            print("INVALID ledger: %s" % args.ledger_file)
            for e in errors:
                print("- %s" % e)
            return 1
        print("VALID ledger: %s" % args.ledger_file)
        return 0
    if args.cmd == "order":
        from . import execution_order as eo

        if args.order_cmd == "build":
            matrix_path = (Path(args.repo_root) / args.matrix
                           if not Path(args.matrix).is_absolute() else Path(args.matrix))
            matrix = eo.load_order(matrix_path)   # 同为 yaml，复用 loader
            meta = {"run_matrix_path": str(args.matrix),
                    "run_matrix_sha256": hashlib.sha256(matrix_path.read_bytes()).hexdigest()}
            body = eo.build_order(matrix, run_matrix_meta=meta)
            out = (Path(args.repo_root) / args.output
                   if not Path(args.output).is_absolute() else Path(args.output))
            eo.write_order(out, body)
            print("wrote %s" % out)
            print("content_sha256: %s" % body["content_sha256"])
            print("production runs: %d   microscope runs: %d   cells: %d"
                  % (len(body["production_order"]), len(body["microscope_order"]),
                     len(body["cells"])))
            sched = sum(1 for c in body["cells"] if c["status"] == eo.SCHEDULABLE)
            print("cells schedulable: %d / %d" % (sched, len(body["cells"])))
            return 0
        body = eo.load_order(args.order_file)
        errors = eo.verify_order(body)
        if errors:
            print("INVALID order file: %s" % args.order_file)
            for e in errors:
                print("- %s" % e)
            return 1
        print("VALID order file: %s (content_sha256=%s)"
              % (args.order_file, body["content_sha256"][:16]))
        return 0
    if args.cmd == "ready":
        from . import ready as ready_mod

        lock = ready_mod.load_lock(Path(args.repo_root) / args.lock
                                   if not Path(args.lock).is_absolute() else args.lock)
        checks = ready_mod.check_readiness(args.repo_root, lock, args.workload)
        ok = ready_mod.passed(checks)
        cats = ready_mod.category_status(checks)
        if args.json:
            print(json.dumps({
                "workload": args.workload, "lock": str(args.lock),
                "passed": ok, "categories": cats,
                "checks": [c._asdict() for c in checks],
            }, ensure_ascii=False, indent=2))
        else:
            if lock is None:
                print("lock       : ⚠ 缺失/不可解析 %s —— 以 lock 为据的检查全 FAIL（fail-closed）"
                      % args.lock)
            print("workload   : %s" % args.workload)
            print()
            for cat in ready_mod.CATEGORIES:
                cat_checks = [c for c in checks if c.category == cat]
                mark = "PASS" if cats.get(cat) else "FAIL"
                print("[%s] %s" % (mark, cat))
                for c in cat_checks:
                    if not c.ok:
                        print("       ✘ %s: %s" % (c.name, c.detail))
            print()
            print("READY      : %s" % ("PASS" if ok else
                                       "FAIL —— 不得开始任何 M6 formal/test/full-production run"))
        return 0 if ok else 1
    if args.cmd == "stream":
        if args.stream_cmd == "build":
            if args.workload == "impromptu":
                from adapters.impromptu.build_stream import build

                root = Path(args.output_root).expanduser()
                output = build(args.variant, root, source_json=args.source_json,
                               nuscenes_root=args.nuscenes_root)
                print(output)
                return 0
            if args.workload == "simlingo":
                from adapters.simlingo.build_stream import build

                root = Path(args.output_root).expanduser()
                kwargs = {}
                if args.simlingo_source_root:
                    kwargs["source_root"] = args.simlingo_source_root
                if args.simlingo_route:
                    kwargs["route_name"] = args.simlingo_route
                output = build(args.variant, root, **kwargs)
                print(output)
                return 0
            if args.workload == "safeauto":
                from adapters.safeauto.build_stream import build

                if args.variant != "offline_eval":
                    raise ValueError("SafeAuto 当前只允许 offline_eval（D32）")
                if not args.safeauto_extraction_path:
                    raise ValueError("SafeAuto offline_eval requires --safeauto-extraction-path")
                output = build(
                    Path(args.output_root).expanduser(),
                    upstream_root=args.safeauto_upstream_root or "~/Code/overdrive_upstream/SafeAuto",
                    extraction_path=args.safeauto_extraction_path,
                    sample_ids=args.safeauto_sample_ids.split(",") if args.safeauto_sample_ids else None,
                    stream_name="bddx_clip_golden" if args.safeauto_sample_ids else "bddx_offline_eval",
                )
                print(output)
                return 0
        if args.stream_cmd == "subset":
            from .stream import feasibility_subset, load_file_stream, validate_stream

            source = load_file_stream(args.source_dir)
            errors = validate_stream(source)
            if errors:
                raise ValueError("source stream 不合法：%s" % "; ".join(errors))
            print(feasibility_subset(args.source_dir, args.output_dir, args.n_frames))
            return 0
        from .stream import load_file_stream, validate_stream
        errors = validate_stream(load_file_stream(args.stream_dir),
                                 check_files=not args.skip_file_check)
        if errors:
            print("INVALID stream: %s" % args.stream_dir)
            for error in errors:
                print("- %s" % error)
            return 1
        print("VALID stream: %s" % args.stream_dir)
        return 0
    return _report(args.run_dir, args.deadline_ms)


if __name__ == "__main__":
    sys.exit(main())
