"""Paired serial full-output confirmation on one FlashDrive identity per process."""
import argparse
import functools
import json
import statistics
import time
import types

from alpamayo_single_frame_search import CONFIRM, INPUT, MODEL, OUT, PROGRAM, SOURCE, FlashDrive, load_program, save, setup
from flashdrive_candidate_probe import import_official, set_seed, tensor_identity


def confirm(block, engine, second_clip=False, full_benchmark=False):
    import torch
    from overdrive.backends.flashdrive import _install_complete_prefix, _valid_traj_forward
    torch.set_num_threads(24)
    torch.set_num_interop_threads(24)
    decision = json.loads((OUT / 'qualification.json').read_text())['delivered']['theta']
    if decision != {'unused': 1}:
        raise RuntimeError(f'qualification selected {decision}; no optimized artifact to confirm')
    inputs = OUT / 'second_clip' if second_clip else INPUT
    targets = list(range(6, 38, 2)) if second_clip else CONFIRM
    if full_benchmark:
        targets = list(range(6, 184, 2))
    program = load_program(PROGRAM)
    backend = FlashDrive()
    official = backend.official = import_official(SOURCE)
    set_seed(2711)
    model = official.flashdrive.from_pretrained(MODEL)
    if engine == 'repaired':
        model._dflash_traj_forward = types.MethodType(_valid_traj_forward, model)
        _install_complete_prefix(model)
    helper = backend.helper = official.load_helper(MODEL)
    backend.processor = helper.get_processor(model.tokenizer)
    backend.vision = [model.tokenizer.convert_tokens_to_ids(t) for t in ('<|vision_start|>', '<|vision_end|>')]
    sample = functools.partial(model.sample_trajectories_streaming, max_new_tokens=128, num_traj_samples=1,
                               temperature=.6, top_p=.98, return_extra=True,
                               diffusion_kwargs=dict(inference_step=8, cache_steps=[3,4,5,6],
                                                     int_method='euler_with_cache'))

    def frame(i):
        start = time.perf_counter_ns()
        prepared = backend.prepare(program.request(program.frame(inputs, i)))
        mid = time.perf_counter_ns()
        set_seed(2711 + i)
        xyz, rot, extra = sample(data=helper.to_device(prepared['data'], 'cuda'))
        if xyz is not None:
            xyz, rot = xyz.cpu(), rot.cpu()
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        timings = dict(prepare_ms=(mid-start)/1e6, model_ms=(end-mid)/1e6, total_ms=(end-start)/1e6)
        result = None if xyz is None else dict(text=str(extra['cot'][0][0][0]), xyz=tensor_identity(xyz),
                                               rot=tensor_identity(rot))
        row = dict(frame=i, **timings, result=result)
        if full_benchmark and xyz is not None:
            row['waypoints'] = xyz.reshape(-1, 3)[:, :2].tolist()
        return row

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        backend.first, backend.slice_window = True, False
        for i in range(targets[0] - 6, targets[0], 2):
            frame(i)
        layers = model._past_key_values.layers
        saved = [(layer.keys.cpu().clone(), layer.values.cpu().clone()) for layer in layers]
        pos = torch.arange(model.prefill_seq_length, device='cuda')
        pos = pos[~torch.isin(pos, model.streaming_cache_position)]
        paths = {}
        for setting in ([0, 1] if block % 2 == 0 else [1, 0]):
            for layer, (k, v) in zip(layers, saved):
                layer.keys.copy_(k)
                layer.values.copy_(v)
            torch.cuda.synchronize()
            backend.slice_window = bool(setting)
            rows = [frame(i) for i in targets]
            assert all(r['result'] is not None for r in rows)
            history = [(tensor_identity(layer.keys.index_select(2, pos)), tensor_identity(layer.values.index_select(2, pos)))
                       for layer in layers]
            paths[setting] = dict(rows=rows, history=history, **{k:statistics.mean(r[k] for r in rows)
                                 for k in ('prepare_ms','model_ms','total_ms')})
    # Check the processor separately, outside both timing windows.
    input_checks = {}
    for i in targets:
        req = program.request(program.frame(inputs, i))
        backend.slice_window = False
        full = backend.prepare(req)['data']['tokenized_data']
        backend.slice_window = True
        sliced = backend.prepare(req)['data']['tokenized_data']
        input_checks[i] = full.keys() == sliced.keys() and all(
            full[k].dtype == sliced[k].dtype and torch.equal(full[k], sliced[k]) for k in full)
    a, b = paths[0], paths[1]
    record = dict(inputs=str(inputs), warm_frames=list(range(targets[0]-6, targets[0], 2)),
                  measured_frames=targets, device=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__), input_checks=input_checks, measured_order=list(paths), engine=engine, block=block, controller_theta=decision, paths=paths,
                  exact=sum(x['result']==y['result'] for x,y in zip(a['rows'],b['rows'])),
                  history_exact=a['history']==b['history'], saved_ms=a['total_ms']-b['total_ms'])
    suffix = '_full_benchmark' if full_benchmark else '_second_clip' if second_clip else ''
    save(OUT / f'pair_{engine}_{block}{suffix}.json', record)
    print(engine, block, 'baseline/candidate ms', a['total_ms'], b['total_ms'],
          'exact', record['exact'], 'KV', record['history_exact'], flush=True)
    if not all(input_checks.values()) or record['exact'] != len(targets) or not record['history_exact']:
        raise RuntimeError('paired execution differs; see saved record')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('block', type=int)
    parser.add_argument('engine', choices=['released','repaired'])
    clips = parser.add_mutually_exclusive_group()
    clips.add_argument('--second-clip', action='store_true')
    clips.add_argument('--full-benchmark', action='store_true')
    args = parser.parse_args()
    setup()
    confirm(args.block, args.engine, args.second_clip, args.full_benchmark)
