"""PyTorch backend for vision-language programs that generate with a Hugging Face language model.

The program's entry provides `load()` (its model as `vlm`, with `language_model`
and the vision encoder at `vision_model.image_encoder.model`), `prepare(bundle,
request)` (the CPU part of a frame, run ahead of the GPU) and `call(bundle,
prepared)` (transfer and the released model call). The backend applies the tool
settings of theta before serving; each is independent unless noted:

* unused=1      -- the language head whose logits nothing reads returns an empty tensor;
* lora=1        -- each LoRA linear adds its scaled delta to the base output in one fused epilogue;
* packed=1      -- q/k/v and gate/up base projections run as one GEMM each;
* position=1    -- the vision position embedding is interpolated once per image size;
* graph=graph   -- fixed-shape CUDA graphs for the language model;
* compile=1     -- a fixed-shape CUDA graph for the vision encoder;
* kv=1          -- earlier tokens' KV is kept within a generation (needs graph=graph).

The tools are in `overdrive.tools` (lora, graphs).
"""
import time
import types

from ..backend import Backend


class PyTorchGraph(Backend):
    name = 'pytorch-graph'
    ops = frozenset({'run'})
    settings = {'graph': ('native', 'graph'), 'kv': (0, 1), 'unused': (0, 1), 'lora': (0, 1), 'packed': (0, 1),
                'position': (0, 1), 'compile': (0, 1)}
    compile_stages = ('vision',)
    needs = {'kv': ('graph', ('graph',))}       # the KV implementation runs on the fixed graphs

    def start(self, program, theta):
        import torch
        from ..tools.lora import install_lora, install_packed, install_position
        self.torch, self.program, self.theta = torch, program, theta
        b = self.bundle = program.load()
        m, self.stream = b['vlm'], None
        llm = m.language_model
        if theta.get('unused'):
            head = llm.model.base_model.model.lm_head
            head.forward = types.MethodType(lambda module, x: x.new_empty((*x.shape[:-1], 0)), head)
        if theta.get('lora'):
            install_lora(m)
        if theta.get('position'):
            install_position(m)
        if theta.get('packed'):
            self.owners = install_packed(m)
        graph = theta.get('graph', 'native') == 'graph'
        if theta.get('kv'):
            assert graph, 'the KV implementation runs on the fixed graphs'
        if graph or theta.get('compile'):
            self.stream = torch.cuda.Stream()
            with torch.inference_mode():
                if graph:
                    self._language(m, llm, bool(theta.get('kv')))
                if theta.get('compile'):
                    self._vision(m)

    def _language(self, m, llm, kv):
        from transformers.models.qwen2 import modeling_qwen2 as qwen
        from ..tools.graphs import CachedForward, LanguageGraphs
        stream = self.stream
        if kv:
            bank = CachedForward(llm)
            bank.native = LanguageGraphs(m, stream)
            greedy = llm.greedy_sample

            def generated(*args, **kwargs):      # request-scoped: the cache starts empty
                bank.reset()
                value = greedy(*args, **kwargs)
                bank.generation = False
                return value
            llm.greedy_sample = generated
        else:
            bank = LanguageGraphs(m, stream)
        llm.forward = bank
        flash = qwen._flash_attention_forward

        def unpadded(*args, **kwargs):
            kwargs['position_ids'] = None
            return flash(*args, **kwargs)
        qwen._flash_attention_forward = unpadded

    def _vision(self, m):
        from ..tools.graphs import capture
        torch = self.torch
        encoder = m.vision_model.image_encoder.model
        extract = encoder.extract_feature
        pixels = torch.zeros(self.bundle['pixels'], dtype=torch.bfloat16, device='cuda')
        vision = capture(lambda: extract(pixels), self.stream)

        def replay(x):
            pixels.copy_(x.reshape_as(pixels))
            vision['graph'].replay()
            return vision['output']
        encoder.extract_feature = replay

    def prepare(self, request):
        return self.program.prepare(self.bundle, request)

    def run(self, prepared):
        torch = self.torch
        start = time.perf_counter()
        with torch.inference_mode():
            if self.stream is None:
                out = self.program.call(self.bundle, prepared)
            else:
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    out = self.program.call(self.bundle, prepared)
                self.stream.synchronize()
        out.engine_ms = (time.perf_counter() - start) * 1000
        return out

    def installed(self):
        llm = self.bundle['vlm'].language_model
        return dict(language_forward=type(llm.forward).__name__,
                    head_deleted=bool(self.theta.get('unused')), vision_graph=bool(self.theta.get('compile')),
                    kv=bool(self.theta.get('kv')), lora=bool(self.theta.get('lora')),
                    packed=bool(self.theta.get('packed')), position=bool(self.theta.get('position')))

    def build(self):
        import torch
        import transformers
        return dict(torch=torch.__version__, transformers=transformers.__version__)
