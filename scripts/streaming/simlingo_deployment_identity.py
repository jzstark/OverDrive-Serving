"""Actual agent setup versus the existing offline loader, without CARLA driving."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path('/home/stark/Code/overdrive_upstream/simlingo')
sys.path[:0] = [str(ROOT/'research/feature_urgency'), str(ROOT/'research/feature_urgency/inference_overlap'),
               str(UPSTREAM), str(UPSTREAM/'team_code'), str(UPSTREAM/'leaderboard'),
               str(UPSTREAM/'scenario_runner'), '/home/stark/software/carla0915/PythonAPI/carla']
import torch
import numpy as np
from experiment_utils import clone, save, sha256


def context(model):
    return dict(torch=torch.__version__, peft=importlib.metadata.version('peft'),
                transformers=importlib.metadata.version('transformers'),
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                default_dtype=str(torch.get_default_dtype()), inference_mode=torch.is_inference_mode_enabled(),
                grad_enabled=torch.is_grad_enabled(), autocast=torch.is_autocast_enabled(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                parameters={n:dict(dtype=str(p.dtype), requires_grad=p.requires_grad, shape=list(p.shape))
                            for n,p in model.named_parameters()},
                buffers={n:dict(dtype=str(p.dtype), shape=list(p.shape)) for n,p in model.named_buffers()})


def digest(model):
    return {n: hashlib.sha256(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
            for n,p in list(model.named_parameters())+list(model.named_buffers())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['agent','offline'], required=True)
    parser.add_argument('--context', choices=['default','matmul_tf32','deployment'], default='default')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False)
    import extract_features as native
    os.environ['AVH_SIMLINGO_BASE_MODEL'] = str(native.BASE)
    os.environ['SAVE_PATH'] = str(args.out)+'/'
    assert not os.environ.get('AVH_SIMLINGO_DETERMINISTIC')
    assert not os.environ.get('AVH_SIMLINGO_DETERMINISM_MODE')
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if args.mode == 'agent':
        from team_code.agent_simlingo import LingoAgent
        agent = object.__new__(LingoAgent)
        agent.setup(str(native.CHECKPOINT)+'+identity')
        model, tokenizer = agent.model, agent.tokenizer
    else:
        torch.set_num_threads(2)  # Existing streaming worker's explicit context.
        model, processor = native.load_model()
        tokenizer = processor.tokenizer if hasattr(processor,'tokenizer') else processor
    identity = dict(mode=args.mode, context_override=args.context, loaded=context(model))
    if args.context != 'default':
        assert args.mode == 'offline'
        torch.backends.cuda.matmul.allow_tf32 = True
        if args.context == 'deployment':
            torch.set_num_threads(24)
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
    save(args.out/'weights.json', digest(model))
    boundaries, handles = [], []
    selected = ['language_model', 'vision_model']
    selected += [n for n,m in model.named_modules() if n.endswith('lora_A.default')][:1]
    selected += [n for n,m in model.named_modules() if n.endswith('lora_B.default')][:1]
    for name in selected:
        module = model.get_submodule(name)
        def before(mod, values, name=name):
            boundaries.append(dict(name=name, tensor_dtypes=[str(v.dtype) for v in values if torch.is_tensor(v)],
                                   parameter_dtypes=sorted({str(p.dtype) for p in mod.parameters()}),
                                   autocast=torch.is_autocast_enabled(), inference_mode=torch.is_inference_mode_enabled()))
        handles.append(module.register_forward_pre_hook(before))
    path = ROOT/'research/feature_urgency/artifacts/event_probe_v2/capture/town05_v2_03_normal/frames.json'
    rows = json.loads(path.read_text())[:4]
    predictions, inputs = [], []
    with torch.inference_mode():
        for i,row in enumerate(rows):
            value = native.driving_input(row, path.parent, tokenizer)
            inputs.append(dict(ids=value.prompt_inference.phrase_ids.cpu(), pixels=value.camera_images.cpu(),
                               speed=value.vehicle_speed.cpu(), target=value.target_point.cpu(),
                               text=value.prompt_inference.language_string))
            predictions.append(clone(model(value), 'cpu'))
            if i == 0:
                identity['first_forward'] = context(model)
                identity['boundaries'] = boundaries.copy()
                for handle in handles:
                    handle.remove()
    torch.save(dict(inputs=inputs, predictions=predictions), args.out/'outputs.pt')
    identity['lora_dtypes'] = sorted({str(p.dtype) for n,p in model.named_parameters() if 'lora_' in n})
    identity['provenance'] = dict(checkpoint_sha256=sha256(native.CHECKPOINT), config_sha256=sha256(native.CONFIG),
        agent_sha256=sha256(UPSTREAM/'team_code/agent_simlingo.py'), input_sha256=sha256(path),
        repo_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        upstream_head=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip(),
        upstream_status=subprocess.check_output(['git','-C',str(UPSTREAM),'status','--porcelain'],text=True),
        scope='4 existing development inputs, unchanged helper prompt, no engine or driving qualification')
    save(args.out/'model_identity.json', identity)
    save(args.out/'complete.json', dict(frames=4, mode=args.mode, context_override=args.context,
                                      lora_dtypes=identity['lora_dtypes']))
    print('IDENTITY_COMPLETE', args.mode, identity['lora_dtypes'], flush=True)


if __name__ == '__main__':
    main()
