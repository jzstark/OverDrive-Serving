"""Correctness gate: every legal SimLingo configuration against the original on 8 development frames."""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'overdrive'))
from overdrive.space import Space
from overdrive.worker import WorkerClient
from overdrive.backends.pytorch_graph import PyTorchGraph

P = ROOT / 'overdrive/examples/simlingo/simlingo.py'
IN = ROOT / 'research/feature_urgency/artifacts/event_probe_v2/capture/town05_v2_03_normal'
OUT = ROOT / 'runs/streaming/simlingo_split_20261205'
FRAMES = 8

space = Space.build(json.loads((P.parent / 'spec.json').read_text()), PyTorchGraph())
keys = [f.key for f in space.factors]
configs = [dict(zip(keys, v)) for v in itertools.product(*(space.by_key[k].choices for k in keys))]
configs = [c for c in configs if space.legal(c) and space.canonical(c) == c]
configs.sort(key=lambda c: c != space.original())          # the original first: it is the reference
print(len(configs), 'configurations', flush=True)

done = {}
path = OUT / 'gate.jsonl'
if path.exists():
    for line in path.read_text().splitlines():
        r = json.loads(line)
        done[Space.key(r['theta'])] = r
ref = done.get(Space.key(space.original()), {}).get('outputs')
with path.open('a') as log:
    for theta in configs:
        if Space.key(theta) in done:
            continue
        row = dict(theta=theta)
        c = WorkerClient(str(P), PyTorchGraph, OUT / 'gate_worker.log')
        try:
            c.call('start', theta=theta)
            outs, ms = [], []
            for f in range(FRAMES):
                r = c.call('run', inputs=str(IN), frame=f)
                outs.append(r['data'])
                ms.append(r['call_ms'])
            row['call_ms_last4'] = sum(ms[4:]) / 4
            if ref is None:
                ref = outs
                row['outputs'] = outs
            row['exact'] = sum(a == b for a, b in zip(outs, ref))
        except Exception as e:
            row['failure'] = f'{type(e).__name__}: {e}'[:300]
        finally:
            c.close()
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(Space.key(theta), row.get('exact', row.get('failure')), round(row.get('call_ms_last4', 0), 1),
              flush=True)
