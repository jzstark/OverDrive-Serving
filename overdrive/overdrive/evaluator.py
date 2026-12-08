"""Evaluator: run a configuration on the backend, time it and record what it produced.

It measures and checks; it decides nothing. Each configuration runs in a fresh
worker process, so a configuration that fails to build or run fails alone and
its failure is recorded against that configuration only.
"""
import statistics
import time

from .program import Output
from .worker import WorkerClient


def as_output(o):
    return Output(o['tokens'], o['text'], data=o.get('data') or {})


class InProcessClient:
    """Worker stand-in for backends that need no separate environment (tests)."""

    def __init__(self, program, backend):
        from .worker import Session
        self.session = Session(program, backend)

    def call(self, cmd, **kw):
        return self.session.handle(cmd, **kw)

    def close(self):
        pass


class Evaluator:
    def __init__(self, program, program_path, backend_cls, log_path=None, in_process=False):
        self.program, self.program_path, self.backend_cls = program, program_path, backend_cls
        self.log_path, self.in_process = log_path, in_process
        self.queries = 0
        self.seconds = 0.0

    def client(self):
        if self.in_process:
            return InProcessClient(self.program, self.backend_cls())
        return WorkerClient(self.program_path, self.backend_cls, self.log_path)

    def measure(self, theta, inputs, frames, warmup=1):
        """Run `theta` on `frames`; return timings, outputs and the installed modules."""
        self.queries += 1
        t0 = time.perf_counter()
        client = self.client()
        row = dict(theta=dict(theta), frames=list(frames), status='ok')
        stage = 'start'
        try:
            row['startup_ms'] = client.call('start', theta=theta)['startup_ms']
            row['installed'] = client.call('installed')
            row['build'] = client.call('build')
            stage = 'run'
            warm, measured = self.program.warmup(frames)
            for f in warm[:max(warmup, len(warm))]:
                client.call('run', inputs=str(inputs), frame=f)
            row['outputs'] = []
            for f in measured:
                r = client.call('run', inputs=str(inputs), frame=f)
                row['outputs'].append(dict(frame=f, **r))
            # per-frame latency of the serial loop: CPU preparation, then the call
            row['call_ms'] = statistics.mean(o['call_ms'] for o in row['outputs'])
            row['prepare_ms'] = statistics.mean(o.get('prepare_ms', 0.0) for o in row['outputs'])
            row['latency_ms'] = row['call_ms'] + row['prepare_ms']
        except Exception as exc:
            row.update(status='failed', failure=dict(stage=stage, kind=type(exc).__name__, message=str(exc)))
        finally:
            client.close()
            row['wall_s'] = time.perf_counter() - t0
            self.seconds += row['wall_s']
        return row

    def plan_study(self, theta, inputs, frames, period_ms, budget_ms, spec, top=3, repeats=2, log=print):
        """Measure stage costs, predict plans, then replay the best ones in real time.

        All in one worker: after warm-up the backend marks its history, and every
        replay starts from that state. Each replayed plan is checked against full
        processing of the same frames. Each plan is replayed `repeats` times and
        judged by its worst replay: near capacity one replay can keep up and the
        next fall behind.
        """
        from . import planner
        from .runtime import run_stream
        ops = self.backend_cls.ops
        split = planner.SPLIT <= set(ops)
        client = self.client()
        out = dict(theta=dict(theta))
        try:
            client.call('start', theta=theta)
            out['installed'], out['build'] = client.call('installed'), client.call('build')
            warm, measured = self.program.warmup(frames)
            for f in warm:
                client.call('run', inputs=str(inputs), frame=f)
            client.call('mark')
            # full processing of every measured frame: the fidelity reference, and the call cost
            reference, costs = {}, dict(call=[], update=[], trajectory=[], prepare=[])
            for f in measured:
                costs['prepare'].append(client.call('prefetch', inputs=str(inputs), frame=f)['prepare_ms'])
                if split:
                    t = time.perf_counter()
                    client.call('ingest', inputs=str(inputs), frame=f)
                    a = time.perf_counter()
                    r = client.call('generate')
                    e = time.perf_counter()
                    client.call('advance')
                    z = time.perf_counter()
                    costs['update'].append((a - t + z - e) * 1000)
                    costs['trajectory'].append((e - a) * 1000)
                else:
                    r = client.call('run', inputs=str(inputs), frame=f)
                    costs['call'].append(r['call_ms'])
                reference[f] = self.program.trajectory(as_output(r))
            costs = {k: v for k, v in costs.items() if v}
            predicted = planner.choose(spec, ops, costs, period_ms, budget_ms, frames=len(measured))
            ranked = sorted((r for r in predicted['rows'] if r['allowed']),
                            key=lambda r: -r['coverage'])
            replay = [r['plan'] for r in ranked if r['keeps_up']][:top]
            if dict(policy='every-m', m=1) not in replay:
                replay.append(dict(policy='every-m', m=1))
            rows = []
            for plan in replay:
                runs = []
                for _ in range(repeats):
                    client.call('reset')
                    published, end, starts = run_stream(client.call, self.program, plan, ops, inputs,
                                                        measured, period_ms)
                    bad = [p['frame'] for p in published
                           if self.program.deviates(p['trajectory'], reference[p['frame']])]
                    pubs = [(p['source_ms'], p['publish_ms']) for p in published]
                    runs.append(dict(published=len(published), coverage=planner.coverage(pubs, budget_ms, end),
                                     deviating=bad, final_lag_ms=starts[-1][2] - starts[-1][1] if starts else 0.0))
                worst = min(runs, key=lambda r: r['coverage'])
                lag = max(r['final_lag_ms'] for r in runs)
                bad = sorted({f for r in runs for f in r['deviating']})
                row = dict(plan=plan, name=planner.name(plan), published=worst['published'],
                           coverage=worst['coverage'], deviating=bad, final_lag_ms=lag,
                           keeps_up=lag <= 2 * period_ms, runs=runs,
                           predicted=next(r['coverage'] for r in predicted['rows'] if r['plan'] == plan))
                log(f"replay {row['name']}: coverage {row['coverage']:.3f} "
                    f"(runs {', '.join('%.3f' % r['coverage'] for r in runs)}; predicted {row['predicted']:.3f}), "
                    f"{len(bad)}/{row['published']} deviate, final lag {lag:.0f} ms")
                rows.append(row)
            client.call('reset')
            good = [r for r in rows if not r['deviating'] and r['keeps_up']]
            out.update(costs=costs, predicted=predicted, replayed=rows,
                       chosen=max(good, key=lambda r: (round(r['coverage'], 6), r['published']))['plan'] if good else None)
        finally:
            client.close()
        return out

    def deviations(self, row, reference):
        """Frames on which `row` deviates from the original under the program's criterion."""
        ref = {o['frame']: o for o in reference['outputs']}
        out = []
        for o in row['outputs']:
            mine = self.program.trajectory(as_output(o))
            theirs = self.program.trajectory(as_output(ref[o['frame']]))
            if self.program.deviates(mine, theirs):
                out.append(o['frame'])
        return out
