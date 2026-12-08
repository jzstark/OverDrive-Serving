"""vLLM backend: a request-level engine, so it exposes only `run`."""
import time

from ..backend import Backend, prefill_template
from ..program import Output


class VLLM(Backend):
    name = 'vllm'
    ops = frozenset({'run'})
    python = '/home/stark/Tools/anaconda3/envs/impromptu-vllm/bin/python'
    # vLLM quantizes the whole model; it has no per-layer precision.
    settings = {'precision': ('bf16', 'fp8'), 'template': (0, 1),
                'spec': (0, 4, 16), 'window': ('2_4', '4_8')}

    def engine_args(self, program, theta):
        args = dict(program.model)
        if theta.get('precision') == 'fp8':
            args['quantization'] = 'fp8'
        if theta.get('spec'):
            lo, hi = map(int, theta.get('window', '2_4').split('_'))
            args['speculative_config'] = dict(method='ngram', num_speculative_tokens=theta['spec'],
                                              prompt_lookup_min=lo, prompt_lookup_max=hi)
        return args

    def rewrite(self, request, program, theta):
        if theta.get('template'):
            request = prefill_template(request, program)
        return request

    # ---------- worker side ----------
    def start(self, program, theta):
        from vllm import LLM
        self.program, self.theta = program, theta
        args = self.engine_args(program, theta)
        args['worker_extension_cls'] = 'overdrive.backends.vllm_inspect.Inspect'
        self.llm = LLM(**args)
        self.tokenizer = self.llm.get_tokenizer()

    def run(self, request):
        from vllm import SamplingParams
        request = self.rewrite(request, self.program, self.theta)
        prompt = dict(prompt_token_ids=list(request.tokens))
        if request.image is not None:
            prompt['multi_modal_data'] = {'image': request.image}
        params = SamplingParams(temperature=request.temperature, max_tokens=request.max_tokens,
                                skip_special_tokens=True)
        start = time.perf_counter()
        out = self.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        engine_ms = (time.perf_counter() - start) * 1000
        restore = list(request.restore)
        text = (self.tokenizer.decode(restore, skip_special_tokens=True) if restore else '') + out.text
        return Output(tokens=restore + list(out.token_ids), text=text, engine_ms=engine_ms)

    def installed(self):
        return self.llm.collective_rpc('overdrive_model_identity')[0]

    def build(self):
        import torch
        import vllm
        return dict(vllm=vllm.__version__, torch=torch.__version__)

    def stop(self):
        del self.llm
