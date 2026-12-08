"""Two eight-query structure searches on SimLingo's split space, each followed by an independent confirmation.

Matches the Q5 measurement of the other programs: wall time of the search on development
inputs plus a fresh-process confirmation of the selected configuration on the same inputs.
Usage: python3 search.py REP
"""
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'overdrive'))
from overdrive.backends.pytorch_graph import PyTorchGraph
from overdrive.evaluator import Evaluator
from overdrive.program import load_program
from overdrive.space import Space
from overdrive.structure import StructureSearch

P = ROOT / 'overdrive/examples/simlingo/simlingo.py'
DEV = ROOT / 'research/feature_urgency/artifacts/event_probe_v2/capture/town05_v2_03_normal'
OUT = ROOT / 'runs/streaming/simlingo_split_20261205'
QUERIES, DEV_FRAMES = 8, 16

rep = int(sys.argv[1])
program = load_program(P)
space = Space.build(program.load_spec(), PyTorchGraph())
frames = program.frame_ids(DEV)[:DEV_FRAMES]
keys = [f.key for f in space.factors]
legal = sum(1 for v in itertools.product(*(space.by_key[k].choices for k in keys))
            if space.legal(dict(zip(keys, v))) and space.canonical(dict(zip(keys, v))) == dict(zip(keys, v)))
ev = Evaluator(program, P, PyTorchGraph, log_path=OUT / f'search_{rep}_worker.log')
lines = []


def log(msg):
    lines.append(msg)
    print(msg, flush=True)


t0 = time.perf_counter()
s = StructureSearch(space, ev, DEV, frames, QUERIES, log=log).run(shortlist=3)
search_s = time.perf_counter() - t0
selected = s['shortlist'][0] if s['shortlist'] else space.original()
t1 = time.perf_counter()
confirmation = ev.measure(selected, DEV, frames)
confirmation_s = time.perf_counter() - t1
ref = {o['frame']: o['data'] for o in s['reference']['outputs']}
exact = sum(o['data'] == ref[o['frame']] for o in confirmation['outputs']) if confirmation['status'] == 'ok' else 0
result = dict(rep=rep, queries=s['queries'], search_s=search_s, confirmation_s=confirmation_s,
              total_min=(search_s + confirmation_s) / 60, selected=selected, selected_key=Space.key(selected),
              original_ms=s['reference']['latency_ms'], confirmed_ms=confirmation.get('latency_ms'),
              confirmed_exact=f'{exact}/{len(frames)}', legal_configurations=legal,
              history=[dict(theta=r['theta'], latency_ms=r.get('latency_ms'), passed=r.get('passed'),
                            status=r.get('status')) for r in s['history']], log=lines)
(OUT / f'search_{rep}.json').write_text(json.dumps(result, indent=1))
print(json.dumps({k: result[k] for k in ('queries', 'search_s', 'confirmation_s', 'total_min', 'selected_key',
                                          'original_ms', 'confirmed_ms', 'confirmed_exact')}))
