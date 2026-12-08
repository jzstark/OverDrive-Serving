"""Bounded local fusion probe using the existing PyTorch backend, not TileOPs.

Preserve the deployed RMSNorm's intermediate cast and SiLU's stored dtype.
Compilation may nevertheless change reductions: whole-request validation is required.
"""
import json
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F


def rms(x, weight, eps):
    dtype = x.dtype
    z = x.float()
    variance = z.pow(2).mean(-1, keepdim=True)
    return weight * (z * torch.rsqrt(variance + eps)).to(dtype)


def gate(x, y):
    return F.silu(x) * y


def compiled_functions():
    return (torch.compile(rms, fullgraph=True, dynamic=True),
            torch.compile(gate, fullgraph=True, dynamic=True))


def synthetic(out):
    torch.manual_seed(772)
    compiled_rms, compiled_gate = compiled_functions()
    rows = []
    start = time.monotonic()
    with torch.inference_mode():
        for n in (1, 17):
            x = torch.randn(1, n, 4096, device='cuda', dtype=torch.float16)
            w = torch.randn(4096, device='cuda', dtype=x.dtype)
            g = torch.randn(1, n, 11008, device='cuda', dtype=x.dtype)
            u = torch.randn_like(g)
            for name, fn, ref, inputs in (
                ('rms', compiled_rms, rms, (x, w, 1e-6)),
                ('gate', compiled_gate, gate, (g, u)),
            ):
                expected = ref(*inputs)
                before = torch.cuda.get_rng_state().clone()
                value = fn(*inputs)
                torch.cuda.synchronize()
                assert value.shape == expected.shape and torch.isfinite(value).all()
                assert torch.equal(before, torch.cuda.get_rng_state())
                torch.testing.assert_close(value, expected, rtol=.01, atol=.01)
                rows.append(dict(name=name, rows=n, exact=torch.equal(value, expected),
                    max_abs=float((value.float()-expected.float()).abs().max())))
    Path(out).write_text(json.dumps(dict(checks=rows, wall_s=time.monotonic()-start,
        torch=torch.__version__, backend='torch.compile; not TileOPs'), indent=2)+'\n')


def install(model, variant):
    body = model.get_model()
    norms = [m for m in body.modules() if type(m).__name__ == 'LlamaRMSNorm']
    mlps = [m for m in body.modules() if type(m).__name__ == 'LlamaMLP']
    assert norms and mlps
    compiled_rms, compiled_gate = compiled_functions() if variant != 'native' else (None, None)
    if variant != 'native':
        for module in norms:
            def forward(self, x):
                return compiled_rms(x, self.weight, self.variance_epsilon)
            module.forward = types.MethodType(forward, module)
    if variant == 'rms_gate_compile':
        assert model.config.hidden_act == 'silu'
        for module in mlps:
            assert module.pretraining_tp == 1
            assert type(module.act_fn).__name__ in ('SiLU', 'SiLUActivation')
            def forward(self, x):
                return self.down_proj(compiled_gate(self.gate_proj(x), self.up_proj(x)))
            module.forward = types.MethodType(forward, module)
    params = dict(body.layers.named_parameters())
    params.update({'final_norm.'+n:p for n,p in body.norm.named_parameters()})
    params.update({'lm_head.'+n:p for n,p in model.lm_head.named_parameters()})
    return dict(variant=variant, rms_modules=len(norms), mlp_modules=len(mlps),
        active_dense_weight_bytes=sum(p.numel()*p.element_size() for p in params.values()),
        dtype_counts={str(dtype):sum(p.numel() for p in params.values() if p.dtype==dtype)
                      for dtype in {p.dtype for p in params.values()}},
        scope='decoder layers+final norm+lm_head; excludes input embedding/vision; not measured DRAM traffic')


class ProfileRequest:
    """Standard PyTorch profiler for a separate, excluded request."""
    def __init__(self, model, out):
        self.model, self.out = model, Path(out)
        self.restores = []
        self.calls = {}

    def __enter__(self):
        for name, module in self.model.named_modules():
            kind = type(module).__name__
            if kind not in ('LlamaRMSNorm', 'LlamaMLP') and name != 'lm_head':
                continue
            original = module.forward
            label = 'od::'+('lm_head' if name=='lm_head' else kind)
            def wrapped(*args, _fn=original, _label=label, **kwargs):
                shape = str(tuple(args[0].shape)) if args else 'kwargs'
                key = _label+' '+shape
                self.calls[key] = self.calls.get(key, 0)+1
                with torch.profiler.record_function(_label):
                    return _fn(*args, **kwargs)
            self.restores.append((module, original))
            module.forward = wrapped
        self.prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA], record_shapes=True)
        self.prof.__enter__()
        return self

    def __exit__(self, *exc):
        self.prof.__exit__(*exc)
        for module, original in self.restores:
            module.forward = original
        self.prof.export_chrome_trace(str(self.out/'profile_trace.json'))
        rows = [dict(key=r.key, count=r.count, self_cuda_us=r.self_cuda_time_total,
                     cuda_us=r.cuda_time_total, self_cpu_us=r.self_cpu_time_total,
                     input_shapes=r.input_shapes)
                for r in self.prof.key_averages(group_by_input_shape=True)]
        (self.out/'profile_ops.json').write_text(json.dumps(dict(rows=rows, calls=self.calls), indent=2)+'\n')


if __name__ == '__main__':
    import sys
    synthetic(sys.argv[1])
