"""Finite stage-cost and skip-generation probe; not a new SDK contract."""
import argparse
import functools
import json
import os
from pathlib import Path
import time
import types

from flashdrive_candidate_probe import (cache_inventory, fingerprints, import_official,
    launch_config, rng_identity, save, set_seed, sha, tensor_identity)


class Ingested(Exception):
    pass


def valid_traj_forward(self, input_ids, position_ids, cache_position):
    """Isolate the current prefix from invalid StaticCache suffix slots."""
    import torch
    def forward(buffers):
        indices = torch.arange(self.max_cache_len, device=buffers['cache_position'].device)
        mask = torch.where(indices[None,None,None,:] <= buffers['cache_position'].reshape(1,1,1,1),
                           0.0, torch.finfo(torch.float32).min)
        return self.vlm.model.language_model(input_ids=buffers['input_ids'],
            position_ids=buffers['position_ids'], past_key_values=self._past_key_values,
            cache_position=buffers['cache_position'], attention_mask=mask, use_cache=True).last_hidden_state
    self._compiled_step('dflash_traj_forward',dict(input_ids=input_ids,
        position_ids=position_ids,cache_position=cache_position),forward)


class StageTrace:
    """Paired events on the calling stream, without per-stage synchronization."""
    names = ('_encode', '_embed_tokens_with_images', '_dflash_prefill',
             '_dflash_generate', '_sample_actions_and_format', '_shift_streaming_kv_cache')

    def __init__(self, model, torch):
        self.torch = torch
        self.enabled = False
        self.skip = False
        self.events = []
        for name in self.names:
            original = getattr(model, name)
            def wrapped(*args, _name=name, _original=original, **kwargs):
                if self.enabled:
                    start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    wall = time.monotonic_ns()
                try:
                    result = _original(*args, **kwargs)
                finally:
                    if self.enabled:
                        end.record()
                        self.events.append((_name, start, end, time.monotonic_ns()-wall))
                if _name == '_dflash_prefill' and self.skip:
                    raise Ingested()
                return result
            setattr(model, name, wrapped)

    def collect(self):
        result = {}
        for name, start, end, wall in self.events:
            item = result.setdefault(name, dict(device_interval_ms=0., host_ns=0, calls=0))
            item['device_interval_ms'] += start.elapsed_time(end)
            item['host_ns'] += wall
            item['calls'] += 1
        self.events.clear()
        return result


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--diagnose', action='store_true')
    p.add_argument('--valid-mask', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    official = import_official(a.source)
    manifest = json.loads((a.input_dir/'complete.json').read_text())
    split = json.loads(Path('findings/streaming/flashdrive_quality_split_20261027.json').read_text())
    assert manifest['entry'] in split['development']
    assert sha(a.input_dir/'inputs.pt') == manifest['inputs_sha256']
    inputs = torch.load(a.input_dir/'inputs.pt', weights_only=True, map_location='cpu')
    inputs = [inputs[0]] + [official.convert_to_streaming_window(x, *manifest['vision_token_ids']) for x in inputs[1:]]
    assert fingerprints(inputs) == json.loads((a.input_dir/'fingerprints.json').read_text())['streaming']
    cache = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    before = cache_inventory(cache)
    save(a.out/'cache_before.json', before)
    record = dict(worker_sha256=sha(__file__), input_manifest=manifest, torch=torch.__version__,
        device=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
        timing='model plus H2D and collection; excludes prepared-input loading and state audit',
        random_protocol='per-window seed 2711+i; separate continuous-RNG diagnostic',
        valid_mask=a.valid_mask, quality='new backend variant, unqualified' if a.valid_mask else 'official candidate, unqualified')
    import atexit
    def finish_inventory():
        after = cache_inventory(cache)
        save(a.out/'cache_after.json', after)
        record['new_cache_records'] = sorted(after.keys()-before.keys())
        record['changed_launches'] = [k for k in before.keys() & after.keys() if launch_config(before[k]) != launch_config(after[k])]
        save(a.out/'complete.json', record)
    atexit.register(finish_inventory)
    set_seed(2711)
    start = time.monotonic_ns()
    model = official.flashdrive.from_pretrained('z-lab/Alpamayo-1.5-10B')
    if a.valid_mask:
        model._dflash_traj_forward = types.MethodType(valid_traj_forward,model)
    helper = official.load_helper('z-lab/Alpamayo-1.5-10B')
    sample = functools.partial(model.sample_trajectories_streaming, max_new_tokens=128,
        num_traj_samples=1, temperature=.6, top_p=.98, return_extra=True,
        diffusion_kwargs=dict(inference_step=8, cache_steps=[3,4,5,6], int_method='euler_with_cache'))
    trace = StageTrace(model, torch)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i, data in enumerate(inputs[:3]):
            set_seed(2711+i)
            sample(data=helper.to_device(data, 'cuda'))
        torch.cuda.synchronize()
        record['load_and_warmup_ns'] = time.monotonic_ns()-start
        save(a.out/'cache_after_warmup.json', cache_inventory(cache))
        snapshot = [(layer.keys.cpu().clone(), layer.values.cpu().clone()) for layer in model._past_key_values.layers]
        positions = torch.arange(model.prefill_seq_length, device='cuda')
        positions = positions[~torch.isin(positions, model.streaming_cache_position)]
        record['state'] = dict(prefix_length=model.prefill_seq_length, live_positions=positions.cpu().tolist(),
            overwrite_positions=model.streaming_cache_position.cpu().tolist(),
            snapshot_bytes=sum(x.numel()*x.element_size() for pair in snapshot for x in pair))
        save(a.out/'identity.json', record)

        def restore():
            for layer, (keys, values) in zip(model._past_key_values.layers, snapshot):
                layer.keys.copy_(keys)
                layer.values.copy_(values)
            torch.cuda.synchronize()

        def history():
            return [dict(keys=tensor_identity(layer.keys.index_select(2, positions)),
                         values=tensor_identity(layer.values.index_select(2, positions)))
                    for layer in model._past_key_values.layers]

        all_rows = {}
        cases = [('reference',1,False,True), ('repeat',1,False,True),
                 ('profile',1,True,True), ('every2',2,True,True), ('every4',4,True,True),
                 ('continuous_full',1,False,False), ('continuous_every2',2,False,False)]
        diagnostic = {}
        action_reference = {}
        original_tail = model._sample_actions_and_format
        if a.diagnose:
            cases = [('reference',1,False,True),('every2',2,False,True)]
            def tail(**kwargs):
                if i in (11,13,15,17):
                    stop = int(kwargs['action_start_pos'][0])
                    prefix = [(x.keys[:,:,:stop].cpu().clone(),x.values[:,:,:stop].cpu().clone())
                              for x in model._past_key_values.layers]
                    key = str(i)
                    detail = dict(stop=stop,ids=kwargs['output_ids'].cpu().tolist())
                    if name == 'reference':
                        action_reference[key] = prefix
                    else:
                        detail['kv_differences'] = []
                        for j, (pair, refpair) in enumerate(zip(prefix,action_reference[key])):
                            for component, current, reference in zip(('keys','values'),pair,refpair):
                                same = current == reference
                                bad = (~same).any(dim=(0,1,3)).nonzero().flatten().tolist()
                                if bad:
                                    detail['kv_differences'].append(dict(layer=j,component=component,positions=bad,
                                        max_abs=float((current.float()-reference.float()).abs().max())))
                    result = original_tail(**kwargs)
                    detail['noise'] = tensor_identity(model._action_noise)
                    detail['trajectory'] = result[0].cpu().tolist()
                    diagnostic[name+'_'+key] = detail
                    save(a.out/'diagnostic.json',diagnostic)
                    return result
                return original_tail(**kwargs)
            model._sample_actions_and_format = tail
        for name, interval, instrument, frame_seed in cases:
            restore()
            set_seed(2714)
            trace.enabled = instrument
            rows = []
            for i in range(3, len(inputs)):
                if frame_seed:
                    set_seed(2711+i)
                rng_before = rng_identity()
                trace.skip = (i-3) % interval != 0
                trace.events.clear()
                torch.cuda.synchronize()
                start = time.monotonic_ns()
                data = helper.to_device(inputs[i], 'cuda')
                torch.cuda.synchronize()
                h2d_ns = time.monotonic_ns()-start
                try:
                    result = sample(data=data)
                except Ingested:
                    model._shift_streaming_kv_cache()
                    result = None
                if result is not None:
                    xyz, rot, extra = result
                    xyz, rot = xyz.cpu(), rot.cpu()
                torch.cuda.synchronize()
                elapsed = time.monotonic_ns()-start
                row = dict(index=i, generated=result is not None, elapsed_ns=elapsed, h2d_ns=h2d_ns,
                    stages=trace.collect(), rng_before=rng_before, rng_after=rng_identity())
                if result is not None:
                    row.update(xyz=tensor_identity(xyz), rot=tensor_identity(rot), cot=str(extra['cot'][0][0][0]))
                row['history'] = history()
                if name not in ('reference','continuous_full'):
                    ref = all_rows['continuous_full' if not frame_seed else 'reference'][i-3]
                    row['history_exact'] = row['history'] == ref['history']
                    row['output_exact'] = None if result is None else all(row[k] == ref[k] for k in ('xyz','rot','cot'))
                rows.append(row)
                save(a.out/(name+'.json'), rows)
                print(name, i, round(elapsed/1e6,2), row.get('history_exact'), row.get('output_exact'), flush=True)
            all_rows[name] = rows
            if not a.diagnose and name in ('repeat','profile','every2','every4'):
                assert all(r['history_exact'] and r['output_exact'] is not False for r in rows), name+' contract mismatch'
        record['completed'] = True
    after = cache_inventory(cache)
    save(a.out/'cache_after.json', after)
    record['new_cache_records'] = sorted(after.keys()-before.keys())
    record['changed_launches'] = [k for k in before.keys() & after.keys() if launch_config(before[k]) != launch_config(after[k])]
    save(a.out/'complete.json', record)


if __name__ == '__main__':
    main()
