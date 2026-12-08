"""Probe each split SimLingo rewrite on its own: does it start, and does it match the original exactly?"""
import json
import sys
import time

sys.path.insert(0, '/home/stark/Code/OverDrive/overdrive')
from overdrive.worker import WorkerClient
from overdrive.backends.pytorch_graph import PyTorchGraph

P = '/home/stark/Code/OverDrive/overdrive/examples/simlingo/simlingo.py'
IN = '/home/stark/Code/OverDrive/research/feature_urgency/artifacts/event_probe_v2/capture/town05_v2_03_normal'
OUT = '/home/stark/Code/OverDrive/runs/streaming/simlingo_split_20261205'
FRAMES = 8
CONFIGS = [{}, dict(lora=1), dict(packed=1), dict(position=1), dict(unused=1), dict(compile=1),
           dict(graph='graph'), dict(graph='graph', kv=1), dict(graph='graph', lora=1, position=1, packed=1)]

ref, rows = None, []
for theta in CONFIGS:
    row = dict(theta=theta)
    c = WorkerClient(P, PyTorchGraph, f'{OUT}/probe_worker.log')
    try:
        t = time.time()
        c.call('start', theta=theta)
        row['start_s'] = time.time() - t
        outs, ms = [], []
        for f in range(FRAMES):
            r = c.call('run', inputs=IN, frame=f)
            outs.append(r['data'])
            ms.append(r['call_ms'])
        row['call_ms_last4'] = sum(ms[4:]) / 4
        if ref is None:
            ref = outs
        row['exact'] = sum(a == b for a, b in zip(outs, ref))
    except Exception as e:                    # record and continue: one failure removes only itself
        row['failure'] = f'{type(e).__name__}: {e}'[:300]
    finally:
        c.close()
    rows.append(row)
    print(json.dumps(row), flush=True)
json.dump(rows, open(f'{OUT}/probe.json', 'w'), indent=1)
