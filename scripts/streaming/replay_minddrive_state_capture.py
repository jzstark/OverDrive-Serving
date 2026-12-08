"""Replay a private capture continuously, restoring only external RNG per tick."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from experiment_utils import clone, compare, outputs, save, sha256
from minddrive_deployment_baseline import full_state
from minddrive_state_capture import execution_context, memory_only, restore_rng, weights_digest
from adapters.minddrive.replay_l2 import _build_released_agent_model, _move_batch_to_cuda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--expected-frames',type=int,choices=[20,200],default=20)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    index = json.loads((args.capture/'index.json').read_text())
    assert len(index['frames']) == args.expected_frames
    assert all(sha256(args.capture/r['path']) == r['sha256'] for r in index['frames'])
    first = torch.load(args.capture/index['frames'][0]['path'], map_location='cpu', weights_only=False)
    context = first['context']
    torch.set_num_threads(context['threads'])
    torch.set_num_interop_threads(context['interop_threads'])
    torch.backends.cuda.matmul.allow_tf32 = context['identity']['matmul_tf32']
    torch.backends.cudnn.allow_tf32 = context['identity']['cudnn_tf32']
    torch.backends.cudnn.benchmark = context['cudnn_benchmark']
    torch.backends.cudnn.deterministic = context['cudnn_deterministic']
    torch.use_deterministic_algorithms(context['deterministic_algorithms'])
    assert context['default_dtype'] == 'torch.float32' and not context['autocast']
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    os.chdir('/opt/MindDrive')
    model = _build_released_agent_model('/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py',
                                        '/opt/MindDrive/ckpts/minddrive_rltrain.pth')
    model.save_path = str(args.out/'native_text')+'/'
    expected_weights = json.loads((args.capture/'weights.json').read_text())
    actual_weights = weights_digest(model)
    weights_check = dict(exact=expected_weights == actual_weights,
                         different=[n for n in expected_weights if expected_weights[n] != actual_weights.get(n)])
    save(args.out/'weights_check.json', weights_check)
    assert weights_check['exact'], weights_check
    from team_code.minddrive_b2d_agent import custom_wrap_fp16_model
    rows = []
    with torch.inference_mode(context['inference_mode']), torch.set_grad_enabled(context['grad_enabled']):
        for ref in index['frames']:
            frame = torch.load(args.capture/ref['path'], map_location='cpu', weights_only=False)
            custom_wrap_fp16_model(model)
            assert execution_context(model) == frame['context']
            # Device transfer follows the agent; do not move CPU metadata tensors indiscriminately.
            call_args = frame['args']
            _move_batch_to_cuda(call_args[0], 'cuda')
            before_check = compare(memory_only(frame['before']), memory_only(clone(full_state(model), 'cpu')))
            restore_rng(frame['before'])
            result = model(*call_args, **frame['kwargs'])
            after = clone(full_state(model), 'cpu')
            row = dict(frame=ref['path'], before_memory=before_check,
                       outputs=compare(frame['outputs'], clone(outputs(result), 'cpu')),
                       after_state=compare(frame['after'], after))
            rows.append(row)
            save(args.out/'checks.json', rows)
            print('REPLAY', ref['path'], row['outputs']['exact'], row['after_state']['exact'], flush=True)
    save(args.out/'complete.json', dict(frames=len(rows), weights_exact=True,
         all_exact=all(r[k]['exact'] for r in rows for k in ('before_memory','outputs','after_state')),
         capture_index_sha256=sha256(args.capture/'index.json'), scope='development model replay only'))


if __name__ == '__main__':
    main()
