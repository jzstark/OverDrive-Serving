"""Experiment B: MindDrive served with a history update on every input and generation by rule.

One process = one build (native or qualified) and one start. Inputs are the prepared model-boundary
tensors of the online 20 Hz capture. A period of T ms takes every (T/50)-th captured frame, so input
spacing equals recorded time; CPU preparation is outside this measurement. The language experts run after a generator boundary placed before the LM head,
so an update can be followed by generation or by closing the continuation.
"""
import argparse
import copy
import inspect
import json
import os
from pathlib import Path
import shutil
import statistics
import textwrap
import time
import types

import numpy as np
import torch
from agent_minddrive_evaluate import digest, memory, restore_memory
from experiment_utils import clone, outputs, save, sha256
from minddrive_artifact_worker import inventory
from minddrive_history_metrics import errors, relative_targets
from minddrive_history_service_rules import RULES, coverage, generate, minimum_interval, take
from minddrive_period_probe import cache_choices
from minddrive_state_capture import restore_rng

BUDGETS_MS = (150, 200, 300, 500, 1000)
PERIODS_MS = (100, 150, 200)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--build', choices=('native', 'qualified'), required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--frames', type=int, default=100, help='offered inputs per stream (smoke runs use fewer)')
    p.add_argument('--rules', nargs='*', default=None)
    a = p.parse_args()
    out = Path('/out'); begin = time.monotonic()
    capture = Path('/capture'); index = json.loads((capture / 'index.json').read_text())['frames']
    assert len(index) == 200
    c = json.loads(Path('/requests.json').read_text())['context']
    assert torch.__version__ == c['torch']
    torch.set_num_threads(c['threads']); torch.set_num_interop_threads(c['interop_threads'])
    torch.backends.cuda.matmul.allow_tf32 = c['identity']['matmul_tf32']
    torch.backends.cudnn.allow_tf32 = c['identity']['cudnn_tf32']
    torch.backends.cudnn.benchmark = c['cudnn_benchmark']
    torch.backends.cudnn.deterministic = c['cudnn_deterministic']
    torch.use_deterministic_algorithms(c['deterministic_algorithms'])
    expected = None
    if a.build == 'qualified':
        seed = Path('/artifact_seed'); manifest = json.loads((seed / 'manifest.json').read_text())
        for name, env in [('inductor', 'TORCHINDUCTOR_CACHE_DIR'), ('triton', 'TRITON_CACHE_DIR')]:
            assert inventory(seed / name) == manifest[name]
            target = Path(os.environ[env]); assert not target.exists(); shutil.copytree(seed / name, target)
        expected = cache_choices(seed / 'inductor'); assert len(expected) == 24
    from mmcv import Config
    from mmcv.models import build_model
    from mmcv.utils import load_checkpoint
    from mmcv.datasets.pipelines import Compose
    from team_code import minddrive_b2d_agent as upstream
    upstream.SAVE_PATH = None
    cfg = Config.fromfile('/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py')
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, '/opt/MindDrive/ckpts/minddrive_rltrain.pth', map_location='cpu')
    model.cuda().eval(); model.save_path = '/out/model_text/'
    assert not hasattr(model, 'planning_memory')
    pipeline = None
    if a.build == 'qualified':
        import importlib.util
        pipeline = Compose([v for v in cfg.inference_only_pipeline if v['type'] != 'LoadMultiViewImageFromFilesInCeph'])
        spec = importlib.util.spec_from_file_location('candidate', '/work/program.py')
        program = importlib.util.module_from_spec(spec); spec.loader.exec_module(program)
        assert program.OPTIONS == dict(token=1, camera=6, half=1, compile=1)
        program.setup(dict(model=model, pipeline=pipeline))

    # Generator boundary before the language experts (same cut as minddrive_split_probe.py).
    original = model.simple_test_pts
    source = textwrap.dedent(inspect.getsource(original))
    marker = '    if self.with_lm_head:\n'
    assert source.count(marker) == 1
    source = source.replace(marker, '    yield None  # history updated; experts follow\n' + marker)
    namespace = dict(original.__func__.__globals__)
    exec(compile(source, '<history-output-boundary>', 'exec'), namespace)
    split = types.MethodType(namespace['simple_test_pts'], model)
    (out / 'split_function.py').write_text(source)
    whole = model.simple_test

    def split_simple_test(img_metas, **data):
        data['img_feats'] = model.extract_feat(data['img'])
        if data['img'].dim() == 4:
            data['img'] = data['img'].unsqueeze(0)
        g = split(img_metas, **data); next(g)
        return g, img_metas

    def finish(ticket):
        g, img_metas = ticket
        try:
            next(g)
        except StopIteration as done:
            bbox_pts, text, lanes, metric = done.value
        else:
            raise AssertionError('more than one boundary')
        bbox_list = [dict() for _ in range(len(img_metas))]
        for r, pts in zip(bbox_list, bbox_pts):
            r['pts_bbox'] = pts; r['metric_results'] = metric
        bbox_list[0]['text_out'] = text; bbox_list[0]['pts_bbox'].update(lanes[0])
        return bbox_list

    streams = {t: list(range(0, 200, t // 50))[:a.frames] for t in PERIODS_MS}
    indices = streams[100]
    needed = set().union(*streams.values())
    frames, poses, times = {}, {}, {}
    for i in range(200):
        path = capture / index[i]['path']; assert sha256(path) == index[i]['sha256']
        f = torch.load(path, map_location='cpu', weights_only=False)
        batch = f['args'][0]; poses[i] = batch['ego_pose'][0][0].tolist(); times[i] = float(batch['timestamp'][0][0])
        if i in needed:
            frames[i] = f
    assert all(abs(times[i + 1] - times[i] - .05) < 1e-6 for i in range(199))

    def enter(i, path):
        f = frames[i]; restore_rng(f['before'])
        args = clone(f['args'], 'cuda'); kwargs = copy.deepcopy(f['kwargs'])
        upstream.custom_wrap_fp16_model(model); torch.compiler.cudagraph_mark_step_begin()
        model.simple_test = path
        try:
            return model(*args, **kwargs)
        finally:
            model.simple_test = whole

    def result(value, i):
        value = clone(outputs(value), 'cpu'); torch.cuda.synchronize()
        return dict(index=i, plan=value['ego_fut_preds'].tolist(), output=digest(value))

    def update(i):
        ticket = enter(i, split_simple_test); torch.cuda.synchronize(); return ticket

    def call(i):
        return result(enter(i, whole), i)

    initial = memory(model)
    with torch.inference_mode(c['inference_mode']), torch.set_grad_enabled(c['grad_enabled']):
        for i in indices[:6]:
            call(i)
        for i in indices[:4]:
            t = update(i)
            if i % 4 == 0:
                result(finish(t), i)
            else:
                t[0].close()
        if expected is not None:
            assert cache_choices(Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])) == expected

        # Pilot: stage costs on the first 12 inputs, three repetitions.
        pilot = []
        for rep in range(3):
            restore_memory(model, initial)
            for i in indices[:12]:
                t0 = time.monotonic_ns(); ticket = update(i); t1 = time.monotonic_ns()
                result(finish(ticket), i); t2 = time.monotonic_ns()
                pilot.append(dict(rep=rep, index=i, update_ms=(t1 - t0) / 1e6, generate_ms=(t2 - t1) / 1e6))
            restore_memory(model, initial)
            for i in indices[:12]:
                torch.cuda.synchronize(); t0 = time.monotonic_ns(); call(i)
                pilot.append(dict(rep=rep, index=i, whole_ms=(time.monotonic_ns() - t0) / 1e6))
        A = statistics.median(r['update_ms'] for r in pilot if 'update_ms' in r)
        G = statistics.median(r['generate_ms'] for r in pilot if 'generate_ms' in r)
        W = statistics.median(r['whole_ms'] for r in pilot if 'whole_ms' in r)
        rules = list(a.rules or RULES)
        rules = rules[a.start % len(rules):] + rules[:a.start % len(rules)]
        m_min = {str(t): minimum_interval(A, G, float(t)) for t in PERIODS_MS}
        decision = dict(update_ms=A, generate_ms=G, whole_ms=W, m_min=m_min, periods_ms=list(PERIODS_MS), rules=rules,
                        rule='all three periods; every-m for m_min outside 2-4 added per period when m_min <= 16')
        save(out / 'pilot.json', dict(rows=pilot, decision=decision))
        print('PILOT', json.dumps(decision), flush=True)

        summaries = []
        for period_ms in PERIODS_MS:
            period = period_ms * 1_000_000; indices = streams[period_ms]
            # Full-history reference for this input sequence: every input, whole call, generated.
            restore_memory(model, initial)
            dense = {i: call(i) for i in indices}
            dense_history = digest(memory(model))
            m = m_min[str(period_ms)]
            extra = [f'every{m}'] if not a.rules and m is not None and 4 < m <= 16 else []
            for rule in rules + extra:
                restore_memory(model, initial); torch.cuda.synchronize()
                rows, published = [], []
                taken, origin = 0, time.monotonic_ns() + 50_000_000
                while taken < len(indices):
                    now = time.monotonic_ns() - origin
                    arrived = min(len(indices), now // period + 1) if now >= 0 else 0
                    pos, dropped = take(rule, arrived, taken)
                    if pos is None:
                        time.sleep(max(0, taken * period - now) / 1e9); continue
                    taken = pos + 1; i = indices[pos]
                    ticket = update(i); updated = time.monotonic_ns() - origin
                    waiting = taken < min(len(indices), updated // period + 1)
                    gen = generate(rule, pos, waiting, taken == len(indices))
                    if gen:
                        published.append(result(finish(ticket), i))
                    else:
                        ticket[0].close()
                    done = time.monotonic_ns() - origin
                    rows.append(dict(position=pos, index=i, dropped=[indices[d] for d in dropped], source_ns=pos * period,
                                     start_ns=now, update_end_ns=updated, publish_ns=done, generated=gen))
                final_history = digest(memory(model))
                accepted = [r['index'] for r in rows]
                if accepted == indices:
                    reference, reference_history = dense, dense_history
                else:
                    restore_memory(model, initial)
                    reference = {i: call(i) for i in accepted}; reference_history = digest(memory(model))
                differing = [o['index'] for o in published if o['output'] != reference[o['index']]['output']]
                deviation = []
                for o in published:
                    d = np.linalg.norm(np.asarray(o['plan']) - np.asarray(dense[o['index']]['plan']), axis=-1)
                    row = dict(index=o['index'], mean_m=float(d.mean()), max_m=float(d.max()),
                               exact_vs_full=o['output'] == dense[o['index']]['output'])
                    if o['index'] + 40 < 200:
                        target = relative_targets(poses[o['index']], [poses[o['index'] + j] for j in (10, 20, 40)])
                        row['errors_m'] = errors(o['plan'], target).tolist()
                        row['full_errors_m'] = errors(dense[o['index']]['plan'], target).tolist()
                    deviation.append(row)
                n = len(indices)
                summary = dict(build=a.build, start=a.start, period_ms=period_ms, rule=rule, offered=n,
                               accepted=len(rows), generated=len(published),
                               dropped=sum(len(r['dropped']) for r in rows),
                               replay_differing=differing, history_exact=final_history == reference_history,
                               history_equals_full=final_history == dense_history,
                               exact_vs_full=sum(r['exact_vs_full'] for r in deviation),
                               mean_deviation_m=float(np.mean([r['mean_m'] for r in deviation])) if deviation else None,
                               events_over_0_5m=sum(r['max_m'] > .5 for r in deviation),
                               drain_ms=rows[-1]['publish_ns'] / 1e6, observation_ms=n * period_ms,
                               final_start_lag_ms=(rows[-1]['start_ns'] - rows[-1]['source_ns']) / 1e6,
                               coverage={str(b): dict(all=coverage(rows, period, n, b * 1_000_000),
                                                     after_1s=coverage(rows, period, n, b * 1_000_000, 1_000_000_000))
                                         for b in BUDGETS_MS})
                save(out / f'{period_ms}ms_{rule}.json', dict(summary=summary, rows=rows, published=published,
                                                             deviation=deviation))
                summaries.append(summary); save(out / 'summaries.json', summaries)
                print('FLOW', json.dumps({k: summary[k] for k in ('period_ms', 'rule', 'generated', 'dropped',
                      'history_exact', 'exact_vs_full', 'drain_ms')}), flush=True)
    complete = dict(build=a.build, start=a.start, frames=len(indices), worker_sha256=sha256(__file__),
                    wall_s=time.monotonic() - begin, pilot=decision,
                    replay_pass=all(not s['replay_differing'] and s['history_exact'] for s in summaries),
                    scope='prepared model-boundary inputs from one captured scene at recorded 100 ms spacing; '
                          'CPU preparation excluded; open loop against the recorded ego path')
    if expected is not None:
        actual = cache_choices(Path(os.environ['TORCHINDUCTOR_CACHE_DIR']))
        complete.update(cache_choices_equal=actual == expected)
    save(out / 'complete.json', complete)
    if pipeline is not None:
        for t in pipeline.transforms:
            if hasattr(t, 'pool'):
                t.pool.shutdown()
    print('SERVICE_COMPLETE', json.dumps(complete), flush=True)


if __name__ == '__main__':
    main()
