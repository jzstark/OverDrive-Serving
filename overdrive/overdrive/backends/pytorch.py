"""PyTorch backend: the program's own PyTorch code, with tools applied as module transforms.

The program's entry provides `load()` (its model and the regions tools act on:
`model`, `decoder`, `layers`, `encode`) and `call(bundle, request)` (one request
as the released code runs it). The backend applies the tool settings of theta to
the loaded modules before serving:

* precision.L<i>  -- 4-bit weights (NF4/FP4) on decoder layer i (bitsandbytes);
* scales          -- compute the 4-bit scales once instead of per token (Hoist);
* graph           -- static decode buffers, optionally replayed as a CUDA graph;
* prefix          -- reuse the KV of a matched embedding prefix within a request;
* feature         -- encode each request's video once for all its questions (Reuse).

Request-scoped caches start empty for every request. The tools are in `overdrive.tools`.
"""
import time
from collections import Counter

from ..backend import Backend


class PyTorch(Backend):
    name = 'pytorch'
    ops = frozenset({'run'})
    python = '/home/stark/Tools/anaconda3/envs/safeauto/bin/python'
    env = dict(LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false')
    settings = {'precision': ('fp16', 'nf4', 'fp4'), 'scales': (0, 1), 'graph': ('native', 'static', 'graph'),
                'prefix': (0, 1), 'feature': (0, 1)}
    per_layer = frozenset({'precision'})

    def start(self, program, theta):
        import torch
        from ..tools.decode import PrefixKVReuse, ScopedMemo, StaticDecode
        from ..tools.quant import hoist_scales, replace_linears
        self.torch, self.program, self.theta = torch, program, theta
        b = self.bundle = program.load()
        layers = b['layers']
        self.quantized = {}
        with torch.inference_mode():
            for i, layer in enumerate(layers):
                q = theta.get(f'precision.L{i}', 'fp16')
                if q in ('nf4', 'fp4'):
                    replace_linears(layer, q)
                    self.quantized[i] = q
            torch.cuda.empty_cache()
            if theta.get('scales'):
                kinds = set(self.quantized.values())
                assert len(kinds) == 1, 'scale precomputation needs one quantized format'
                hoist_scales(layers)
        forward = b['decoder'].forward
        self.static = None
        if theta.get('graph', 'native') != 'native':
            self.static = StaticDecode(b['decoder'], theta['graph'] == 'graph', valid_length=True)
            forward = self.static
        self.kv = PrefixKVReuse(forward, bool(theta.get('prefix')))
        b['decoder'].forward = self.kv
        self.features = ScopedMemo()
        encode = b['model'].encode_videos
        if theta.get('feature'):
            def cached(videos):
                key = tuple(id(t) for t in _flatten(videos))
                return self.features.get(key, lambda: encode(videos))
            b['model'].encode_videos = cached

    def run(self, request):
        self.kv.begin()
        self.features.begin()
        start = time.perf_counter()
        out = self.program.call(self.bundle, request)
        self.torch.cuda.synchronize()
        out.engine_ms = (time.perf_counter() - start) * 1000
        return out

    def installed(self):
        import torch
        kinds = Counter()
        for i, layer in enumerate(self.bundle['layers']):
            for m in layer.modules():
                if type(m).__name__ == 'Linear4bit':
                    kinds[f'{m.weight.quant_type}'] += 1
                elif isinstance(m, torch.nn.Linear):
                    kinds['fp16'] += 1
        return dict(linear_modules=dict(kinds), quantized_layers={str(k): v for k, v in sorted(self.quantized.items())},
                    static_decode=self.theta.get('graph', 'native'), prefix_kv=bool(self.theta.get('prefix')),
                    feature_reuse=bool(self.theta.get('feature')), scales=bool(self.theta.get('scales')))

    def build(self):
        import torch
        out = dict(torch=torch.__version__)
        try:
            from importlib.metadata import version
            out['bitsandbytes'] = version('bitsandbytes')
        except Exception:
            pass
        return out


def _flatten(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flatten(y)
    else:
        yield x

