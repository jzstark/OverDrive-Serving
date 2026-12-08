"""Bounded official-backend candidates; no changes to the shared selector."""
import argparse
from collections.abc import Mapping
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import time

MODEL = 'z-lab/Alpamayo-1.5-10B'
CLIP = '87147a1b-3eef-4c25-94d2-ec7718a49a7a'
REVISION = '39414de6f0ab867238ad6a0299fcd18b26081b42'


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(4 * 1024**2):
            h.update(chunk)
    return h.hexdigest()


def tensor_identity(x):
    import torch
    x = x.detach().cpu().contiguous()
    return dict(shape=list(x.shape), dtype=str(x.dtype),
                sha256=hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())


def fingerprints(x):
    import torch
    if isinstance(x, torch.Tensor):
        return tensor_identity(x)
    if isinstance(x, Mapping):
        return {k: fingerprints(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [fingerprints(v) for v in x]
    return x


def launch_config(config):
    metadata = {'time_taken_ms', 'configs_hash', 'found_by_coordesc', 'triton_cache_hash'}
    return {k: v for k, v in config.items() if k not in metadata}


def cache_inventory(root):
    root = Path(root)
    return {str(p.relative_to(root)): json.loads(p.read_text())
            for p in sorted(root.rglob('*.best_config'))}


def import_official(source):
    spec = importlib.util.spec_from_file_location('official_infer', source / 'scripts/infer.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_seed(value):
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def rng_identity():
    import torch
    return {'cpu': tensor_identity(torch.get_rng_state()),
            'cuda': tensor_identity(torch.cuda.get_rng_state())}


def prepare(args, official):
    import torch
    import physical_ai_av
    from huggingface_hub import constants
    from huggingface_hub.utils import reset_sessions
    original = physical_ai_av.PhysicalAIAVDatasetInterface

    class PinnedDataset(original):
        def __init__(self):
            super().__init__(revision=REVISION, cache_dir=str(args.dataset_cache))
            self.fs.open = functools.partial(self.fs.open, revision=REVISION)

    physical_ai_av.PhysicalAIAVDatasetInterface = PinnedDataset
    cls = official.flashdrive.resolve_model_class(MODEL)
    config = cls.config_class.from_pretrained(MODEL)
    # Upstream method uses only config; no manually reconstructed tokenizer.
    tokenizer = cls._build_tokenizer(None, config)
    helper = official.load_helper(MODEL)
    processor = helper.get_processor(tokenizer)
    constants.HF_HUB_OFFLINE = False
    reset_sessions()
    start = time.monotonic_ns()
    inputs = official.create_inputs(helper, processor, 24, CLIP, 1700000, 100000, True)
    prepare_ns = time.monotonic_ns() - start
    identities = fingerprints(inputs)
    prior = json.loads(args.reference_inputs.read_text())
    assert identities[:12] == prior, 'Prepared inputs differ from the official smoke inputs'
    # Serialize plain mappings to avoid loading framework-specific pickle classes.
    plain = [{**x, 'tokenized_data': dict(x['tokenized_data'])} for x in inputs]
    torch.save(plain, args.out / 'inputs.pt')
    save(args.out / 'fingerprints.json', identities)
    save(args.out / 'complete.json', dict(clip=CLIP, dataset_revision=REVISION,
         windows=24, prepare_ns=prepare_ns, bytes=(args.out/'inputs.pt').stat().st_size,
         input_sha256=sha(args.out/'inputs.pt'), first_12_exact=True,
         tokenizer_vocab_sha256=hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
         official_entry_sha256=sha(args.source/'scripts/infer.py')))


def run(args, official):
    import torch
    import torch._inductor.config as inductor_config
    import transformers
    start_total = time.monotonic_ns()
    torch.cuda.reset_peak_memory_stats()
    record = dict(model=MODEL, compile=args.compile, action_cache=args.action_cache,
        purpose='timing_screen; cross-clip driving qualification pending',
        torch=torch.__version__, transformers=transformers.__version__,
        driver_device=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(), matmul_precision=torch.get_float32_matmul_precision(),
        source_entry_sha256=sha(args.source/'scripts/infer.py'), worker_sha256=sha(__file__),
        kernel_cache_dir=os.environ['TORCHINDUCTOR_CACHE_DIR'],
        input_manifest=json.loads((args.inputs.parent/'complete.json').read_text()))
    before = cache_inventory(record['kernel_cache_dir'])
    save(args.out/'cache_before.json', before)
    assert sha(args.inputs) == record['input_manifest']['input_sha256']
    load_start = time.monotonic_ns()
    inputs = torch.load(args.inputs, map_location='cpu', weights_only=True)
    record['input_load_ns'] = time.monotonic_ns()-load_start
    assert len(inputs) == 24
    set_seed(2711)
    original_load = torch.nn.Module.load_state_dict
    load_reports = []

    def audit_load(module, *a, **kw):
        result = original_load(module, *a, **kw)
        quant_missing = [k for k in result.missing_keys if '.qlinear.' in k or '.rotation.' in k]
        if quant_missing:
            load_reports.append(dict(missing=list(result.missing_keys),
                quant_missing=quant_missing, unexpected=list(result.unexpected_keys),
                all_quant_missing_none_bias=all(k.endswith('.bias') and
                    module.get_submodule(k.rsplit('.', 1)[0]).bias is None for k in quant_missing)))
        return result

    torch.nn.Module.load_state_dict = audit_load
    load_start = time.monotonic_ns()
    try:
        model = official.flashdrive.from_pretrained(MODEL,
            torch_compile=None if args.compile == 'none' else 'max-autotune')
    finally:
        torch.nn.Module.load_state_dict = original_load
    torch.cuda.synchronize()
    record['model_load_ns'] = time.monotonic_ns()-load_start
    save(args.out/'load_keys.json', load_reports)
    assert len(load_reports) == 1 and load_reports[0]['all_quant_missing_none_bias']
    assert len(load_reports[0]['quant_missing']) == 252
    record['inductor_context'] = {k: getattr(inductor_config, k) for k in
        ('coordinate_descent_tuning', 'autotune_local_cache', 'fx_graph_cache')}
    record['mode_options'] = ({} if args.compile == 'none' else
        torch._inductor.list_mode_options()['max-autotune'])
    helper = official.load_helper(MODEL)
    cache_steps = [] if args.action_cache == 'off' else [3,4,5,6]
    sample = functools.partial(model.sample_trajectories_streaming, max_new_tokens=128,
        temperature=0.6, top_p=0.98, num_traj_samples=1, return_extra=True,
        diffusion_kwargs=dict(inference_step=8, cache_steps=cache_steps, int_method='euler_with_cache'))
    rows = []
    try:
        for i, data in enumerate(inputs):
            set_seed(2711+i)
            rng_before = rng_identity()
            torch.cuda.synchronize()
            t0 = time.monotonic_ns()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                xyz, rot, extra = sample(data=helper.to_device(data, 'cuda'))
            assert (xyz is None) == (i == 0), 'Unexpected streaming prefill/state transition'
            if xyz is not None:
                # Match the official shipping/collection/minADE boundary.
                min_ade, _ = official.compute_min_ade(data['ego_future_xyz'], xyz)
                xyz_cpu, rot_cpu = xyz.cpu(), rot.cpu()
            torch.cuda.synchronize()
            elapsed = time.monotonic_ns()-t0
            row = dict(index=i, seed=2711+i, warmup=i<3, elapsed_ns=elapsed,
                       rng_before=rng_before, rng_after=rng_identity(), prefill_only=xyz is None)
            if xyz is not None:
                assert torch.isfinite(xyz_cpu).all() and torch.isfinite(rot_cpu).all()
                row.update(minADE_m=min_ade, cot=str(extra['cot'][0][0][0]),
                    xyz=tensor_identity(xyz_cpu), rot=tensor_identity(rot_cpu),
                    trajectory=xyz_cpu.tolist(), rotation=rot_cpu.tolist())
            rows.append(row)
            save(args.out/'rows.json', rows)
            if i == 2:
                save(args.out/'cache_after_warmup.json', cache_inventory(record['kernel_cache_dir']))
            print('WINDOW', i, round(elapsed/1e6, 2), 'warmup' if i<3 else 'timed', flush=True)
        record['warmup_calls_ns'] = sum(r['elapsed_ns'] for r in rows[:3])
        record['timed_calls_ns'] = sum(r['elapsed_ns'] for r in rows[3:])
        record['blocks_ms'] = [sum(r['elapsed_ns'] for r in rows[3+7*b:10+7*b])/7e6 for b in range(3)]
        record['final_kv'] = [dict(keys=tensor_identity(x.keys), values=tensor_identity(x.values))
                              for x in model._past_key_values.layers]
        record['completed'] = True
    finally:
        after = cache_inventory(record['kernel_cache_dir'])
        save(args.out/'cache_after.json', after)
        record['cache_existing_launch_changes'] = [k for k in before.keys() & after.keys()
             if launch_config(before[k]) != launch_config(after[k])]
        record['cache_new_records'] = sorted(after.keys()-before.keys())
        record['total_worker_ns'] = time.monotonic_ns()-start_total
        record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        save(args.out/'complete.json', record)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--mode', choices=['prepare','run'], required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--compile', choices=['none','max-autotune'], default='max-autotune')
    p.add_argument('--action-cache', choices=['on','off'], default='on')
    p.add_argument('--dataset-cache', type=Path)
    p.add_argument('--reference-inputs', type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    assert shutil.disk_usage(args.out).free >= 25*1024**3
    os.environ['HF_HUB_OFFLINE'] = '1'
    official = import_official(args.source)
    if args.mode == 'prepare':
        prepare(args, official)
    else:
        run(args, official)


if __name__ == '__main__':
    main()
