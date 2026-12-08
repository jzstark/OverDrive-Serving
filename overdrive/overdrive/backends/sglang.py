"""SGLang backend: a request-level engine, so it exposes only `run`.

The same program entry and spec as on vLLM; only the translation of tool
settings into engine arguments differs. SGLang 0.4.7 here offers FP8 weights;
template prefill is the backend-independent request rewrite.
"""
import base64
import io
import time

from ..backend import Backend, prefill_template
from ..program import Output

# vLLM-style program.model keys -> sgl.Engine arguments
_ARGS = dict(model='model_path', trust_remote_code='trust_remote_code', gpu_memory_utilization='mem_fraction_static',
             max_model_len='context_length')


class SGLang(Backend):
    name = 'sglang'
    ops = frozenset({'run'})
    python = '/home/stark/Tools/anaconda3/envs/impromptu-golden/bin/python'
    settings = {'precision': ('bf16', 'fp8'), 'template': (0, 1)}

    def engine_args(self, program, theta):
        args = {_ARGS[k]: v for k, v in program.model.items() if k in _ARGS}
        if 'enforce_eager' in program.model:
            args['disable_cuda_graph'] = bool(program.model['enforce_eager'])
        if theta.get('precision') == 'fp8':
            args['quantization'] = 'fp8'
        return args

    def rewrite(self, request, program, theta):
        return prefill_template(request, program) if theta.get('template') else request

    def start(self, program, theta):
        import sglang as sgl
        from transformers import AutoTokenizer
        self.program, self.theta = program, theta
        self.args = self.engine_args(program, theta)
        self.engine = sgl.Engine(**self.args, chunked_prefill_size=-1, log_level='error')
        self.tokenizer = AutoTokenizer.from_pretrained(self.args['model_path'], trust_remote_code=True)

    def run(self, request):
        request = self.rewrite(request, self.program, self.theta)
        image = None
        if request.image is not None:
            buf = io.BytesIO()
            request.image.save(buf, format='PNG')
            image = ['data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()]
        start = time.perf_counter()
        out = self.engine.generate(input_ids=list(request.tokens), image_data=image,
                                   sampling_params=dict(temperature=request.temperature,
                                                        max_new_tokens=request.max_tokens))
        engine_ms = (time.perf_counter() - start) * 1000
        restore = list(request.restore)
        text = (self.tokenizer.decode(restore, skip_special_tokens=True) if restore else '') + out['text']
        return Output(tokens=restore + list(out.get('output_ids') or []), text=text, engine_ms=engine_ms)

    def installed(self):
        """The arguments the engine resolved (get_server_info blocks in SGLang 0.4.7)."""
        sa = getattr(self.engine, 'server_args', None)
        keep = ('quantization', 'dtype', 'kv_cache_dtype', 'disable_cuda_graph', 'model_path', 'attention_backend')
        return {k: str(getattr(sa, k)) for k in keep if hasattr(sa, k)} or dict(requested=self.args)

    def build(self):
        import sglang
        import torch
        return dict(sglang=sglang.__version__, torch=torch.__version__)

    def stop(self):
        self.engine.shutdown()
