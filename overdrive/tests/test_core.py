"""CPU tests of OverDrive's core with fake backends and programs."""
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'overdrive'))

from overdrive import Backend, Output, Program, Request             # noqa: E402
from overdrive import delivery as dl                                 # noqa: E402
from overdrive import planner                                        # noqa: E402
from overdrive.backends.vllm import VLLM                             # noqa: E402
from overdrive.evaluator import Evaluator, InProcessClient           # noqa: E402
from overdrive.executor import Executor                              # noqa: E402
from overdrive.qualifier import qualify, upper_bound                 # noqa: E402
from overdrive.runtime import report, run_stream                     # noqa: E402
from overdrive.search import search                                  # noqa: E402
from overdrive.space import Space                                    # noqa: E402

DESC = ROOT / 'scripts/streaming/program_descriptions'
IMPROMPTU = json.loads((ROOT / 'overdrive/examples/impromptu/spec.json').read_text())


def load(name):
    return json.loads((DESC / f'{name}.json').read_text())


# ------------------------------------------------------------------ space
def test_impromptu_space_on_vllm_matches_the_hand_written_set():
    space = Space.build(IMPROMPTU, VLLM())
    assert {f.key: f.choices for f in space.factors} == {
        'precision': ('bf16', 'fp8'), 'template': (0, 1), 'spec': (0, 4, 16), 'window': ('2_4', '4_8')}
    assert space.declared_size() == 24
    assert len(space.groups()) == 1                      # all factors touch decode
    combos = list(space.combos(space.groups()[0], space.original()))
    assert len(combos) + 1 == 20                         # window merged when spec == 0
    assert [r['applied'] for r in space.report] == [True]  # the declared equivalence is implied


def test_unjustified_narrowing_is_reported_and_not_applied():
    spec = dict(IMPROMPTU, factors=[dict(key='precision', choices=['bf16'])])
    space = Space.build(spec, VLLM())
    assert space.by_key['precision'].choices == ('bf16', 'fp8')
    assert space.report[0]['applied'] is False


class PerLayer(Backend):
    name = 'perlayer'
    settings = {'precision': ('fp16', 'nf4', 'fp4')}
    per_layer = frozenset({'precision'})


def test_per_layer_precision_is_32_factors_never_enumerated():
    spec = load('safeauto')
    for s in spec['stages']:
        if 'weights' in s['reads'] and s['id'] in ('prefill', 'decode'):
            s['layers'] = 32
    spec.pop('factors', None)
    spec.pop('constraints', None)
    t = time.perf_counter()
    space = Space.build(spec, PerLayer())
    assert len(space.factors) == 32 and space.declared_size() == 3 ** 32
    first = next(space.combos([f.key for f in space.factors], space.original()))
    assert time.perf_counter() - t < 1.0 and sum(v != 'fp16' for v in first.values()) == 1


def test_minddrive_space_rebuilds_the_declared_factors_from_structure():
    from overdrive.backends.pytorch_stream import PyTorchStream
    spec = json.loads((ROOT / 'overdrive/examples/minddrive/spec.json').read_text())
    declared = {f['key']: tuple(f['stages']) for f in load('minddrive')['factors']}
    space = Space.build(spec, PyTorchStream())
    found = {f.key: f.stages for f in space.factors}
    # the research description named them token/camera/half/compile
    assert found['init'] == ('token_setup',) and found['workers'] == declared['camera']
    assert set(declared['half']) <= set(found['precision']) and set(declared['compile']) <= set(found['compile'])
    assert space.declared_size() == 2 * 2 * 3 * 2
    spec['values']['cameras']['items'] = 2              # workers never exceed the items
    assert 'workers' not in Space.build(spec, PyTorchStream()).by_key


def test_simlingo_tools_follow_the_analyzer_decisions():
    from overdrive.backends.pytorch_graph import PyTorchGraph
    spec = json.loads((ROOT / 'overdrive/examples/simlingo/spec.json').read_text())
    space = Space.build(spec, PyTorchGraph())
    assert {f.key: f.stages for f in space.factors} == {
        'graph': ('language', 'unused_vocabulary', 'sample'), 'compile': ('vision',), 'kv': ('language',),
        'unused': ('unused_vocabulary',), 'lora': ('language',), 'packed': ('language',), 'position': ('vision',)}
    assert space.contract(dict(space.original(), kv=1, unused=1, lora=1, position=1)) == 'exact'
    assert not space.legal(dict(space.original(), kv=1))            # the KV runs on the fixed graphs
    assert space.legal(dict(space.original(), graph='graph', kv=1))


def test_alpamayo_window_slice_requires_unconsumed_patches():
    from overdrive.backend import get_backend
    spec = json.loads((ROOT / 'overdrive/examples/alpamayo/spec.json').read_text())
    backend = get_backend('flashdrive-released')()
    space = Space.build(spec, backend)
    assert space.by_key['unused'].stages == ('prepare_discarded_streaming_images',)
    assert space.declared_size() == 2
    assert backend.ops == {'run'}
    assert get_backend('flashdrive').ops == {'ingest', 'generate', 'advance'}
    spec['observable_outputs'].append('discarded_streaming_patches')
    spec['values']['other'] = dict(scope='frame')
    spec['stages'].append(dict(spec['stages'][0], id='other_stage', outputs=['other']))
    assert 'unused' not in Space.build(spec, backend).by_key


def test_a_failed_run_removes_only_itself():
    space = Space.build(IMPROMPTU, VLLM())
    fp8 = dict(space.original(), precision='fp8')
    cond = dict(inputs='dev', frames=[0, 1])
    space.record_failure(fp8, cond, 'OutOfMemoryError')
    assert space.failed(fp8, cond)
    assert not space.failed(dict(fp8, template=1), cond)
    assert not space.failed(fp8, dict(cond, frames=[2]))


# ------------------------------------------------------------------ plans
class Split(Backend):
    name = 'split'
    ops = frozenset({'ingest', 'generate', 'advance'})


def offered(spec, ops):
    return {planner.name(p) for p in planner.candidate_plans() if planner.allowed(p, ops, spec)[0]}


def test_plans_need_both_backend_operations_and_keep_work():
    # Impromptu has no history: a request-level backend may drop frames.
    assert offered(IMPROMPTU, VLLM.ops) >= {'every-1', 'every-2', 'latest-ready'}
    assert 'ingestion-first' not in offered(IMPROMPTU, VLLM.ops)
    # SafeAuto has no model memory, but prepare advances a random state the next request reads.
    assert offered(load('safeauto'), VLLM.ops) == {'every-1'}
    # Alpamayo keeps history: split operations allow every-m and ingestion-first, never latest-ready.
    alp = offered(load('alpamayo'), Split.ops)
    assert {'every-2', 'ingestion-first'} <= alp and 'latest-ready' not in alp
    assert offered(load('alpamayo'), VLLM.ops) == {'every-1'}


def test_capacity_selects_latest_ready_when_full_processing_falls_behind():
    p = planner.choose(IMPROMPTU, VLLM.ops, dict(call=[700.0]), period_ms=500, budget_ms=1000)
    rows = {r['name']: r for r in p['rows']}
    assert rows['every-1']['keeps_up'] is False
    assert planner.name(p['chosen']) in ('latest-ready', 'every-2')
    p = planner.choose(IMPROMPTU, VLLM.ops, dict(call=[300.0]), period_ms=500, budget_ms=1000)
    assert planner.name(p['chosen']) in ('every-1', 'latest-ready')


def test_split_capacity_matches_figure_12():
    p = planner.choose(load('alpamayo'), Split.ops, dict(update=[92.0], trajectory=[121.0]),
                       period_ms=200, budget_ms=400)
    rows = {r['name']: r for r in p['rows']}
    assert rows['every-1']['keeps_up'] is False and rows['every-2']['keeps_up'] is True


# ------------------------------------------------------------------ executor
class Counting(Split):
    def __init__(self):
        self.calls = []

    def ingest(self, frame):
        self.calls.append('ingest')

    def generate(self):
        self.calls.append('generate')
        return Output([1], 'y')

    def advance(self):
        self.calls.append('advance')


def test_every_ingested_frame_advances_history_exactly_once():
    b = Counting()
    calls = {'ingest': lambda **k: b.ingest(None), 'generate': lambda **k: b.generate(),
             'advance': lambda **k: b.advance()}
    ex = Executor(lambda cmd, **k: calls[cmd](**k))
    for i in range(10):
        ex.release(ex.ingest('in', i, i * 100.0), generate=i % 2 == 0)
    assert b.calls.count('advance') == 10 == ex.ingested == ex.advanced
    assert b.calls.count('generate') == 5
    lease = ex.ingest('in', 10, 1000.0)
    with pytest.raises(RuntimeError):
        ex.ingest('in', 11, 1100.0)
    ex.release(lease, generate=False)


# ------------------------------------------------------------------ end to end (fake engine)
SPEC_FAKE = json.loads(json.dumps(IMPROMPTU))


class FakeProgram(Program):
    spec = str(ROOT / 'overdrive/examples/impromptu/spec.json')
    model = {}

    def frame_ids(self, inputs):
        return list(range(12))

    def frame(self, inputs, frame_id):
        return frame_id

    def request(self, frame):
        return Request(tokens=[frame], max_tokens=10, frame_id=frame)

    def trajectory(self, out):
        return float(out.text)

    def deviates(self, t, r):
        return abs(t - r) > 0.5

    def value(self, name):
        return [7, 7, 7]


class FakeEngine(Backend):
    """Speeds: fp8 and template help; spec=16 is wrong on frame 5 and on many unseen frames."""
    name = 'fakeengine'
    settings = VLLM.settings

    def start(self, program, theta):
        if theta.get('spec') == 4 and theta.get('window') == '4_8':
            raise MemoryError('fake build failure')
        self.theta = theta

    def run(self, request):
        th, f = self.theta, request.frame_id
        ms = 10 - 3 * (th['precision'] == 'fp8') - 4 * th['template'] - (1 if th['spec'] else 0)
        wrong = th['spec'] == 16 and (f == 5 or f > 6)
        time.sleep(ms / 1000)
        return Output([f], str(f + (1.0 if wrong else 0.0)))

    def installed(self):
        return dict(methods={'Fp8LinearMethod': 1} if self.theta['precision'] == 'fp8' else {})


def test_optimize_flow_on_a_fake_engine():
    program = FakeProgram()
    space = Space.build(program.load_spec(), FakeEngine())
    ev = Evaluator(program, None, FakeEngine, in_process=True)
    s = search(space, ev, 'dev', [0, 1, 2, 3, 4, 5], budget=25, log=lambda m: None)
    assert all(t['spec'] != 16 for t in s['shortlist'])           # dev check catches frame 5
    failed = [r for r in s['history'] if r['status'] == 'failed']
    assert failed and space.failed(failed[0]['theta'], dict(inputs='dev', frames=[0, 1, 2, 3, 4, 5]))
    q = qualify(ev, s['shortlist'], space.original(), 'dev', list(range(6, 12)), alpha=0.0,
                log=lambda m: None)
    assert q['delivered']['theta']['precision'] == 'fp8' and q['delivered']['theta']['template'] == 1


def test_upper_bound_is_conservative():
    assert upper_bound(0, 107, 107, 0.05) == 0
    assert upper_bound(0, 50, 1000, 0.05) > 0
    assert upper_bound(2, 50, 1000, 0.05) > upper_bound(0, 50, 1000, 0.05)


def test_qualification_counts_only_frames_that_publish_outputs():
    class WarmProgram(FakeProgram):
        def warmup(self, frames):
            return frames[:3], frames[3:]

    program = WarmProgram()
    original = Space.build(program.load_spec(), FakeEngine()).original()
    ev = Evaluator(program, None, FakeEngine, in_process=True)
    q = qualify(ev, [dict(original, spec=16)], original, 'clip', [1, 2, 3, 4, 5, 6], alpha=0.25)
    assert q['population'] == 3 and q['rows'][0]['deviations'] == [5]
    assert q['rows'][0]['deviation_fraction'] == 1 / 3 and not q['rows'][0]['admitted']


def test_delivery_identity_check(tmp_path):
    program = FakeProgram()
    d = dict(identity=dict(program=program.identity(), backend_source=FakeEngine.source_identity(),
                           weights='w', build={}, installed={'methods': {}}))
    assert dl.check(d, program, FakeEngine, installed={'methods': {}}, build={}, weights='w') == []
    assert dl.check(d, program, FakeEngine, installed={'methods': {'Fp8LinearMethod': 1}}) != []


def test_runtime_replays_a_request_level_plan():
    program = FakeProgram()
    client = InProcessClient(program, FakeEngine())
    client.call('start', theta=dict(precision='bf16', template=0, spec=0, window='2_4'))
    pubs, end, _ = run_stream(client.call, program, dict(policy='latest-ready'), FakeEngine.ops, 'x',
                           list(range(8)), period_ms=5)
    rep = report(pubs, end, 50, list(range(8)))
    assert 0 < rep['published'] <= 8 and 0 <= rep['coverage'] <= 1


# ------------------------------------------------------------------ measured plan choice (split backend)
class FakeHistoryProgram(FakeProgram):
    spec = str(ROOT / 'overdrive/examples/alpamayo/spec.json')

    def frame_ids(self, inputs):
        return list(range(40))

    def warmup(self, frames):
        return list(frames)[:2], list(frames)[2:]

    def trajectory(self, out):
        return out.data['h']

    def deviates(self, t, r):
        return t != r


class FakeStream(Backend):
    """History = number of frames advanced; update 8 ms, trajectory 14 ms; period 20 ms."""
    name = 'fakestream'
    ops = frozenset({'ingest', 'generate', 'advance'})

    def start(self, program, theta):
        self.h, self.saved, self.pending = 0, 0, None

    def ingest(self, request):
        assert self.pending is None
        time.sleep(0.006)
        self.pending = request.frame_id

    def generate(self):
        time.sleep(0.014)
        return Output([], '', data=dict(h=(self.h, self.pending)))

    def advance(self):
        time.sleep(0.002)
        self.h += 1
        self.pending = None

    def run(self, request):
        self.ingest(request)
        out = self.generate()
        self.advance()
        return out

    def mark(self):
        self.saved = self.h

    def reset(self):
        self.h, self.pending = self.saved, None


def test_plan_study_chooses_by_measured_coverage_and_checks_fidelity():
    program = FakeHistoryProgram()
    ev = Evaluator(program, None, FakeStream, in_process=True)
    study = ev.plan_study({}, 'x', program.frame_ids('x'), period_ms=20, budget_ms=40,
                          spec=program.load_spec(), log=lambda m: None)
    rows = {r['name']: r for r in study['replayed']}
    assert not rows['every-1']['keeps_up']
    assert all(not r['deviating'] for r in study['replayed'])        # history kept: equal to full processing
    assert study['chosen'] is not None and study['chosen'] != dict(policy='every-m', m=1)


# ------------------------------------------------------------------ structure-guided search
from overdrive.space import Factor, Tool                             # noqa: E402
from overdrive.structure import StructureSearch                      # noqa: E402


class TwoGroups(Tool):
    """a, b on stage s1; c on stage s2; d per-layer on s3 (8 layers)."""
    name = 'two'

    def factors(self, spec, backend):
        return [Factor('a', 'two', (0, 1), ('s1',), 'numeric'), Factor('b', 'two', (0, 1), ('s1',), 'numeric'),
                Factor('c', 'two', (0, 1), ('s2',), 'numeric')]


class Interacting(Backend):
    """c saves 30 ms alone, a saves 30 ms alone, together only 30 ms: a and c interact."""
    name = 'interacting'

    def start(self, program, theta):
        self.t = theta

    def run(self, request):
        t = self.t
        ms = 100 - 30 * t['a'] - 30 * t['c'] + 30 * (t['a'] and t['c']) - 5 * t['b']
        time.sleep(ms / 2000)
        return Output([request.frame_id], str(float(request.frame_id)))


def test_cross_group_check_merges_interacting_groups():
    program = FakeProgram()
    space = Space([f for f in TwoGroups().factors(None, None)], tools=(TwoGroups(),))
    ev = Evaluator(program, None, Interacting, in_process=True)
    r = StructureSearch(space, ev, 'x', [0, 1], budget=8, log=lambda m: None).run()
    assert sorted(map(sorted, r['initial_groups'])) == [['a', 'b'], ['c']]
    assert any(e['kind'] == 'merge' and set(e['axes']) == {'a', 'c'} for e in r['events'])
    assert len(r['final_groups']) == 1


class Layers(Tool):
    name = 'layers'

    def factors(self, spec, backend):
        return [Factor(f'precision.L{i}', 'layers', ('fp16', 'nf4'), ('decode',), 'numeric') for i in range(8)]


class LayerEngine(Backend):
    """Each nf4 layer saves 10 ms; layers 2 and 5 in nf4 change frame 1's output."""
    name = 'layerengine'

    def start(self, program, theta):
        self.t = theta

    def run(self, request):
        q = [i for i in range(8) if self.t[f'precision.L{i}'] == 'nf4']
        time.sleep((100 - 10 * len(q)) / 1000)
        wrong = request.frame_id == 1 and (2 in q or 5 in q)
        return Output([request.frame_id], str(request.frame_id + (1.0 if wrong else 0.0)))


def test_layerwise_search_finds_a_mixed_assignment():
    program = FakeProgram()
    space = Space(Layers().factors(None, None), tools=(Layers(),))
    ev = Evaluator(program, None, LayerEngine, in_process=True)
    r = StructureSearch(space, ev, 'x', [0, 1, 2], budget=40, log=lambda m: None, large_group=64).run()
    best = r['shortlist'][0]
    nf4 = {i for i in range(8) if best[f'precision.L{i}'] == 'nf4'}
    assert 2 not in nf4 and 5 not in nf4 and len(nf4) == 6
