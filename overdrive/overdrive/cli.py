"""`overdrive optimize` writes a delivery; `overdrive serve` runs it on a stream."""
import argparse
import json
import sys
import time
from pathlib import Path

from . import delivery as dl
from . import planner
from .backend import get_backend
from .evaluator import Evaluator
from .program import load_program
from .qualifier import qualify
from .runtime import report, run_stream, save
from .structure import StructureSearch
from .space import Space
from .worker import WorkerClient


def log(msg):
    print(f'[overdrive {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def _split(program, dev, unseen, n_dev, n_unseen):
    dev_ids = program.frame_ids(dev)[:n_dev]
    pool = [f for f in program.frame_ids(unseen) if not (Path(dev) == Path(unseen) and f in dev_ids)]
    return dev_ids, pool[:n_unseen] if n_unseen else pool


def optimize(a):
    program = load_program(a.program)
    spec = program.load_spec()
    backend_cls = get_backend(a.backend)
    space = Space.build(spec, backend_cls())
    out = Path(a.workdir or Path(a.program).resolve().parent / 'od_out')
    out.mkdir(parents=True, exist_ok=True)
    log(f'space on {backend_cls.name}: {len(space.factors)} factors, {space.declared_size()} declared '
        f'configurations')
    for r in space.report:
        log(f"declaration {r['declared']}: {'applied' if r['applied'] else 'not applied'} ({r['reason']})")
    dev_ids, unseen_ids = _split(program, a.dev, a.unseen, a.dev_frames, a.unseen_frames)
    log(f'{len(dev_ids)} development and {len(unseen_ids)} unseen inputs')
    ev = Evaluator(program, Path(a.program).resolve(), backend_cls, log_path=out / 'worker.log')

    if space.factors:
        s = StructureSearch(space, ev, a.dev, dev_ids, a.queries, log=log).run(shortlist=a.shortlist)
        log(f"shortlist after {s['queries']} queries: {[space.key(t) for t in s['shortlist']]}")
        q = qualify(ev, s['shortlist'], space.original(), a.unseen, unseen_ids, a.alpha, log=log)
        theta = q['delivered']['theta']
        log(f"delivered theta {space.key(theta)}: {q['delivered']['latency_ms']:.1f} ms per call on unseen inputs")
    else:
        s = q = None
        theta = space.original()
        log('no tool setting applies on this backend: theta is the original program')

    stream = a.stream or a.dev
    frames = program.frame_ids(stream)[:a.plan_frames or None]
    study = ev.plan_study(theta, stream, frames, a.period, a.age_budget, spec, log=log)
    for r in study['predicted']['rows']:
        if not r['allowed']:
            log(f"plan {r['name']}: not offered ({r['reason']})")
    search_hash = dl.record(out / 'search.json', s)
    fidelity_hash = dl.record(out / 'fidelity.json', q)
    service_hash = dl.record(out / 'service.json', dict(study, period_ms=a.period, age_budget_ms=a.age_budget))
    plan = None
    if study['chosen']:
        best = next(r for r in study['replayed'] if r['plan'] == study['chosen'])
        plan = dict(study['chosen'], period_ms=a.period, age_budget_ms=a.age_budget, chosen_by='planner',
                    measured_coverage=best['coverage'], service=service_hash)
        log(f"plan {best['name']} at T={a.period} ms, B={a.age_budget} ms: measured coverage {best['coverage']:.3f}")
    else:
        log('no replayed plan keeps up with faithful trajectories at this period')
    chosen = dict(build=study['build'], installed=study['installed'])
    model_dir = program.model.get('model')
    d = dict(
        program=dict(path=str(Path(a.program).resolve())),
        backend=backend_cls.name,
        theta=theta,
        plan=plan,
        identity=dict(program=program.identity(), backend_source=backend_cls.source_identity(),
                      weights=dl.weights_identity(model_dir) if model_dir else None,
                      build=chosen.get('build'), installed=chosen.get('installed'),
                      fidelity=fidelity_hash, search=search_hash),
        space=dict(factors={f.key: list(f.choices) for f in space.factors},
                   declared_configurations=space.declared_size(), groups=space.groups(),
                   declarations=space.report),
        cost=dict(queries=ev.queries, seconds=round(ev.seconds, 1)),
        records=dict(search=str(out / 'search.json'), fidelity=str(out / 'fidelity.json'),
                     service=str(out / 'service.json')))
    dest = Path(a.out or out / (Path(a.program).stem + '.delivery.json'))
    dl.write(dest, d)
    log(f'wrote {dest}')


def replan(a):
    """Reuse a delivery at a new period or age budget.

    Keep theta and choose the plan again from its measured costs; if no plan keeps
    up, try the other implementations that passed the fidelity checks, fastest
    first; only then report the bottleneck.
    """
    old = dl.read(a.reuse)
    program = load_program(old['program']['path'])
    backend_cls = get_backend(old['backend'])
    bad = dl.check(old, program, backend_cls)
    if bad:
        sys.exit('identity mismatch, evidence not reusable: ' + '; '.join(bad))
    out = Path(a.workdir or Path(a.reuse).resolve().parent / f'replan_{int(a.period)}_{int(a.age_budget)}')
    out.mkdir(parents=True, exist_ok=True)
    candidates = [old['theta']]
    fid_path = Path(old['records']['fidelity'])
    if old['identity']['fidelity'] and fid_path.exists():
        import hashlib
        if hashlib.sha256(fid_path.read_bytes()).hexdigest() != old['identity']['fidelity']:
            sys.exit('fidelity record changed since the delivery was written')
        fid = json.loads(fid_path.read_text())
        others = sorted((r for r in (fid or {}).get('rows', []) if r.get('admitted') and r['theta'] != old['theta']),
                        key=lambda r: r['latency_ms'])
        candidates += [r['theta'] for r in others]
    ev = Evaluator(program, Path(old['program']['path']), backend_cls, log_path=out / 'worker.log')
    stream = a.stream or a.dev
    frames = program.frame_ids(stream)[:a.plan_frames or None]
    spec = program.load_spec()
    for rank, theta in enumerate(candidates):
        log(f"{'kept' if rank == 0 else 'qualified alternative'} theta {theta} at T={a.period} ms")
        study = ev.plan_study(theta, stream, frames, a.period, a.age_budget, spec, log=log)
        if study['chosen']:
            service_hash = dl.record(out / 'service.json', dict(study, period_ms=a.period,
                                                                 age_budget_ms=a.age_budget))
            best = next(r for r in study['replayed'] if r['plan'] == study['chosen'])
            d = dict(old, theta=theta,
                     plan=dict(study['chosen'], period_ms=a.period, age_budget_ms=a.age_budget,
                               chosen_by='planner', measured_coverage=best['coverage'], service=service_hash),
                     reused=dict(delivery=str(Path(a.reuse).resolve()), theta_rank=rank),
                     records=dict(old['records'], service=str(out / 'service.json')))
            d['identity'] = dict(old['identity'], build=study['build'], installed=study['installed'])
            dest = Path(a.out or out / Path(a.reuse).name)
            dl.write(dest, d)
            log(f"plan {best['name']}: measured coverage {best['coverage']:.3f}; wrote {dest}")
            return
    costs = study['costs']
    mean = lambda k: sum(costs[k]) / len(costs[k]) if costs.get(k) else None
    sys.exit(f"no qualified implementation keeps up at T={a.period} ms: update {mean('update')} ms, "
             f"call {mean('call')} ms, CPU preparation {mean('prepare')} ms per input; search again "
             f"(overdrive optimize) or relax the period")


def serve(a):
    d = dl.read(a.delivery)
    program = load_program(d['program']['path'])
    backend_cls = get_backend(d['backend'])
    if d['plan'] is None:
        sys.exit('delivery has no plan: no allowed plan keeps up at its period')
    model_dir = program.model.get('model')
    bad = dl.check(d, program, backend_cls,
                   weights=None if a.skip_weights or not model_dir else dl.weights_identity(model_dir))
    out = Path(a.out or Path(a.delivery).resolve().parent / 'serve')
    out.mkdir(parents=True, exist_ok=True)
    client = WorkerClient(d['program']['path'], backend_cls, out / 'worker.log')
    try:
        client.call('start', theta=d['theta'])
        bad += dl.check(d, program, backend_cls, installed=client.call('installed'), build=client.call('build'))
        if bad:
            sys.exit('identity mismatch, evidence not reusable: ' + '; '.join(bad))
        log('identity matches the delivery')
        frames = program.frame_ids(a.stream)[:a.frames] if a.frames else program.frame_ids(a.stream)
        warm, frames = program.warmup(frames)
        for f in warm:                                                       # warm-up, not published
            client.call('run', inputs=str(a.stream), frame=f)
        plan = d['plan']
        published, end, _ = run_stream(client.call, program, plan, backend_cls.ops, a.stream, frames,
                                    plan['period_ms'], log=log)
    finally:
        client.close()
    rep = report(published, end, d['plan']['age_budget_ms'], frames)
    save(out / 'published.jsonl', published)
    (out / 'report.json').write_text(json.dumps(dict(rep, plan=plan), indent=1))
    log(f"published {rep['published']}/{rep['offered']} trajectories, coverage at "
        f"{plan['age_budget_ms']} ms = {rep['coverage']:.3f}, median age {rep['median_age_ms']:.0f} ms")


def main(argv=None):
    p = argparse.ArgumentParser(prog='overdrive')
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('optimize', help='write a delivery for a program')
    o.add_argument('program', nargs='?')
    o.add_argument('--reuse', help='an earlier delivery: keep its evidence and choose the plan again')
    o.add_argument('--backend')
    o.add_argument('--dev')
    o.add_argument('--unseen')
    o.add_argument('--period', type=float, required=True, help='input period T (ms)')
    o.add_argument('--age-budget', type=float, required=True, help='age budget B (ms)')
    o.add_argument('--alpha', type=float, help='fidelity budget')
    o.add_argument('--queries', type=int, default=20)
    o.add_argument('--shortlist', type=int, default=3)
    o.add_argument('--dev-frames', type=int, default=4)
    o.add_argument('--unseen-frames', type=int, default=0)
    o.add_argument('--stream', help='inputs for the plan replay (default: --dev)')
    o.add_argument('--plan-frames', type=int, default=0)
    o.add_argument('--workdir')
    o.add_argument('--out')
    s = sub.add_parser('serve', help='run a delivery on a stream')
    s.add_argument('delivery')
    s.add_argument('--stream', required=True)
    s.add_argument('--frames', type=int, default=0)
    s.add_argument('--skip-weights', action='store_true')
    s.add_argument('--out')
    a = p.parse_args(argv)
    if a.cmd == 'optimize' and a.reuse:
        replan(a)
    elif a.cmd == 'optimize':
        missing = [k for k in ('program', 'backend', 'dev', 'unseen', 'alpha') if getattr(a, k) is None]
        if missing:
            p.error('optimize needs ' + ', '.join('--' + k for k in missing))
        optimize(a)
    else:
        serve(a)


if __name__ == '__main__':
    main()
