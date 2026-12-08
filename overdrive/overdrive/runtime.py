"""Runtime: run a delivered plan on a stream, inside OverDrive's own process.

The plan never reaches the engine. It acts at two points: when the runtime takes
a frame from the queue (latest-ready picks the newest waiting frame there) and,
on a backend with ingest, after the frame is ingested (ingestion-first looks at
the queue again). The engine sees only calls.
"""
import json
import time
from pathlib import Path

from .executor import Executor
from .planner import SPLIT, coverage
from .program import Output


def run_stream(call, program, plan, ops, inputs, frames, period_ms, log=print):
    """Replay `frames` at `period_ms`; return published (frame, source_ms, publish_ms, trajectory)."""
    delay_ms = 50.0
    call('stream', inputs=str(inputs), frames=list(frames), period_ms=period_ms, delay_ms=delay_ms)
    t0 = time.perf_counter() + delay_ms / 1000       # camera clock: frame i arrives at t0 + i * period
    now = lambda: (time.perf_counter() - t0) * 1000
    arrival = [i * period_ms for i in range(len(frames))]

    def wait(i):
        delay = arrival[i] - now()
        if delay > 0:
            time.sleep(delay / 1000)

    def newest():
        t = now()
        return max(j for j in range(len(frames)) if arrival[j] <= t)

    published, starts = [], []

    def publish(i, out):
        traj = program.trajectory(Output(out['tokens'], out['text'], data=out.get('data') or {}))
        published.append(dict(frame=frames[i], source_ms=arrival[i], publish_ms=now(), trajectory=traj))

    policy, m = plan['policy'], plan.get('m', 1)
    if SPLIT <= set(ops) and policy != 'latest-ready':
        ex = Executor(call)
        for i in range(len(frames)):
            wait(i)
            starts.append((i, arrival[i], now()))
            lease = ex.ingest(inputs, frames[i], arrival[i])
            if policy == 'ingestion-first':     # a pending update: the next frame is prepared
                want = not (i + 1 < len(frames) and call('ready', frame=frames[i + 1]))
            else:
                want = i % m == 0
            out = ex.release(lease, generate=want)
            if want:
                publish(i, out)
        assert ex.advanced == ex.ingested
    elif policy == 'latest-ready':
        i = 0
        while i < len(frames):
            wait(i)
            j = newest()
            starts.append((j, arrival[j], now()))
            if SPLIT <= set(ops):
                ex = Executor(call)
                out = ex.release(ex.ingest(inputs, frames[j], arrival[j]), generate=True)
            else:
                out = call('run', inputs=str(inputs), frame=frames[j])
            publish(j, out)
            i = j + 1
    else:
        for i in range(0, len(frames), m):
            wait(i)
            starts.append((i, arrival[i], now()))
            publish(i, call('run', inputs=str(inputs), frame=frames[i]))
    end = max(len(frames) * period_ms, max(p['publish_ms'] for p in published))
    return published, end, starts


def report(published, end_ms, budget_ms, frames):
    pubs = [(p['source_ms'], p['publish_ms']) for p in published]
    ages = [p['publish_ms'] - p['source_ms'] for p in published]
    return dict(offered=len(frames), published=len(published), coverage=coverage(pubs, budget_ms, end_ms),
                median_age_ms=sorted(ages)[len(ages) // 2] if ages else None)


def save(path, rows):
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows))
