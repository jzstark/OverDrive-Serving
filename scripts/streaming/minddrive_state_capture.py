"""Private development capture at the released model boundary; no SDK schema."""
import hashlib
import importlib.metadata
import random
import time
from pathlib import Path

import numpy as np
import torch
from experiment_utils import clone, compare, outputs, save, sha256
from minddrive_deployment_baseline import full_state, identity


def execution_context(model):
    return dict(identity=identity(model), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), peft=importlib.metadata.version('peft'),
                threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled(),
                autocast=torch.is_autocast_enabled(), default_dtype=str(torch.get_default_dtype()),
                requires_grad={n: p.requires_grad for n, p in model.named_parameters()})


def weights_digest(model):
    result = {}
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        value = tensor.detach().cpu().contiguous()
        digest = hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        result[name] = dict(shape=list(value.shape), dtype=str(value.dtype), sha256=digest)
    return result


def restore_rng(snapshot):
    torch.set_rng_state(snapshot['rng']['cpu'])
    torch.cuda.set_rng_state(snapshot['rng']['cuda'])
    rng = snapshot['numpy_rng']
    np.random.set_state((rng[0], rng[1].numpy().astype(np.uint32), *rng[2:]))
    random.setstate(snapshot['python_rng'])


def memory_only(snapshot):
    return {k: v for k, v in snapshot.items() if k not in ('rng', 'numpy_rng', 'python_rng')}


class Recorder:
    def __init__(self, model, directory):
        self.model, self.directory = model, Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.rows = []
        self.original = model.forward
        save(self.directory/'weights.json', weights_digest(model))
        model.forward = self.forward

    def forward(self, *args, **kwargs):
        context = execution_context(self.model)
        before = clone(full_state(self.model), 'cpu')
        captured_args, captured_kwargs = clone(args, 'cpu'), clone(kwargs, 'cpu')
        result = self.original(*args, **kwargs)
        after = clone(full_state(self.model), 'cpu')
        filename = '%03d.pt' % len(self.rows)
        path = self.directory/filename
        torch.save(dict(args=captured_args, kwargs=captured_kwargs, before=before, after=after,
                        outputs=clone(outputs(result), 'cpu'), context=context), path)
        self.rows.append(dict(path=filename, sha256=sha256(path)))
        save(self.directory/'index.json', dict(frames=self.rows, scope='model boundary development replay'))
        return result


def calibration(directory):
    """Synthetic history/RNG exercise before observing the real model."""
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.map_head = torch.nn.Module()
            self.pts_bbox_head = torch.nn.Module()
            self.map_head.memory_value = None
        def forward(self, data, return_loss=False):
            x = data['x']
            value = x + torch.rand_like(x) + np.random.rand() + random.random()
            if self.map_head.memory_value is not None:
                value = value + self.map_head.memory_value
            self.map_head.memory_value = value.clone()
            x.add_(1)
            return [dict(pts_bbox=dict(ego_fut_preds=value))]
    from experiment_utils import restore
    model = Tiny().cuda()
    initial = clone(full_state(model))
    batches = [dict(x=torch.ones(2, device='cuda')) for _ in range(2)]
    reference = [clone(outputs(model(clone(x))), 'cpu') for x in batches]
    expected_state = clone(full_state(model), 'cpu')
    restore(model, initial)
    restore_rng(clone(initial, 'cpu'))
    recorder = Recorder(model, directory)
    start = time.monotonic_ns()
    observed = [clone(outputs(model(clone(x))), 'cpu') for x in batches]
    elapsed = time.monotonic_ns()-start
    assert all(compare(a, b)['exact'] for a, b in zip(reference, observed))
    assert compare(expected_state, clone(full_state(model), 'cpu'))['exact']
    first = torch.load(Path(directory)/'000.pt', map_location='cpu', weights_only=False)
    assert torch.equal(first['args'][0]['x'], torch.ones(2))
    assert first['before']['map']['memory_value'] is None
    assert torch.is_tensor(first['after']['map']['memory_value'])
    return dict(outputs_exact=True, history_rng_exact=True, pre_mutation_input=True,
                two_record_calls_ns=elapsed,
                scope='synthetic observation cost, not model performance')
