"""D114 development worker: real JPEG/CPU/H2D through complete trajectories.

Reuses the already measured KV/Graph implementation. No upstream files or
checkpoints are modified; references and all warmup are outside the timed stream.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import subprocess

from avh_sdk import clock
from avh_sdk.adapter import WorkloadAdapter


ROOT = Path(__file__).resolve().parents[2]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class LanguageCallCounter:
    """Count CPU-side calls without inspecting tensors or synchronizing CUDA."""
    def __init__(self, llm):
        self.llm = llm
        self.forward, self.greedy = llm.forward, llm.greedy_sample
        self.active = False
        self.generation = self.action = 0

        def forward(*args, **kwargs):
            if self.active:
                self.generation += 1
            else:
                self.action += 1
            return self.forward(*args, **kwargs)

        def greedy(*args, **kwargs):
            self.generation = self.action = 0
            self.active = True
            try:
                return self.greedy(*args, **kwargs)
            finally:
                self.active = False

        llm.forward, llm.greedy_sample = forward, greedy

    def snapshot(self):
        return dict(generation_forward_calls=self.generation, action_forward_calls=self.action)

    def restore(self):
        self.llm.forward, self.llm.greedy_sample = self.forward, self.greedy


class StreamingAdapter(WorkloadAdapter):
    def setup(self, cfg):
        import torch
        self.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(17)
        execution_context = cfg.get('execution_context', 'legacy_offline')
        if execution_context not in ('legacy_offline', 'deployment'):
            raise ValueError('unsupported SimLingo execution context')
        self.out = Path(cfg['out_dir'])
        self.path = Path(cfg['frames_path'])
        self.rows = json.loads(self.path.read_text())
        self.mode = cfg.get('mode', 'kv_graph')
        self.prompt_mode = cfg.get('prompt_mode', 'direct')
        if self.prompt_mode not in ('direct', 'description'):
            raise ValueError('unsupported prompt mode')
        if self.prompt_mode == 'description' and (execution_context != 'deployment' or self.mode == 'kv_graph'):
            raise ValueError('description stream requires deployment native/no-KV configuration')
        self.prompt = 'Predict the waypoints.' if self.prompt_mode == 'direct' else 'What should the ego do next?'
        self.cpu_policy = cfg.get('cpu_policy', 'selected_then_prepare')
        if self.mode not in ('native', 'kv_graph', 'no_kv_graph'):
            raise ValueError('unsupported SimLingo configuration')
        if self.cpu_policy not in ('selected_then_prepare', 'arrival_prefetch'):
            raise ValueError('unsupported CPU policy')
        for p in ['scripts/streaming', 'research/feature_urgency', 'research/feature_urgency/inference_overlap']:
            sys.path.insert(0, str(ROOT/p))
        import extract_features as native
        import transformers.dynamic_module_utils as dynamic
        from three_channel import tree
        native.ROOT = self.out
        dynamic.HF_MODULES_CACHE = str(self.out/'hf_modules')
        self.tree = tree
        if execution_context == 'deployment':
            import numpy as np
            from simlingo_deployment_identity import context, digest
            from team_code.agent_simlingo import LingoAgent
            assert not os.environ.get('AVH_SIMLINGO_DETERMINISTIC')
            assert not os.environ.get('AVH_SIMLINGO_DETERMINISM_MODE')
            os.environ['AVH_SIMLINGO_BASE_MODEL'] = str(native.BASE)
            os.environ['SAVE_PATH'] = str(self.out)+'/'
            torch.set_num_threads(24)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            self.agent = object.__new__(LingoAgent)
            self.agent.setup(str(native.CHECKPOINT)+'+deployed_stream')
            self.model, self.tokenizer = self.agent.model, self.agent.tokenizer
            (self.out/'weights.json').write_text(json.dumps(digest(self.model), indent=2)+'\n')
            with torch.inference_mode():
                identity = dict(context=context(self.model), prompt=self.prompt,
                    upstream_default_use_cot=self.agent.config.use_cot,
                    scope=self.prompt_mode+' prompt; deployment context; development replay')
            (self.out/'model_identity.json').write_text(json.dumps(identity, indent=2)+'\n')
        else:
            self.model, processor = native.load_model()
            self.tokenizer = getattr(processor, 'tokenizer', processor)
        source = inspect.getsource(native.driving_input)
        assert source.count('.cuda()') == 4 and source.count('device="cuda"') == 2
        cpu_source = source.replace('.cuda()', '').replace('device="cuda"', 'device="cpu"')
        cpu_source = cpu_source.replace('What should the ego do next?', self.prompt)
        ns = dict(native.driving_input.__globals__)
        exec(compile(cpu_source, '<streaming_cpu_input>', 'exec'), ns)
        self.build = ns['driving_input']
        self.references = {}
        self.reference_calls = {}
        self.counter = LanguageCallCounter(self.model.language_model)
        self.stream = torch.cuda.Stream()
        with torch.inference_mode(), (self.out/'native_references.jsonl').open('w') as refs:
            # Reference hashes only; image/GPU inputs are released each iteration.
            for i, row in enumerate(self.rows):
                cpu = self.build(row, self.path.parent, self.tokenizer)
                item = tree(cpu, lambda x: x.cuda())
                result = self.serialize(self.model(item))
                self.references[i] = fingerprint(result)
                self.reference_calls[i] = self.counter.snapshot()
                refs.write(json.dumps(dict(frame_id=i, output=result, calls=self.reference_calls[i]))+'\n')
            self.counter.restore()
            if self.mode != 'native':
                self.install_cached()
            self.counter = LanguageCallCounter(self.model.language_model)
            if self.mode != 'native':
                for i, row in enumerate(self.rows):
                    cpu = self.build(row, self.path.parent, self.tokenizer)
                    item = tree(cpu, lambda x: x.cuda())
                    value = self.predict(item)
                    if fingerprint(self.serialize(value)) != self.references[i]:
                        raise ValueError('optimized output differs from native on development frame %d' % i)
                    if self.counter.snapshot() != self.reference_calls[i]:
                        raise ValueError('generation call count differs from native')
                self.bank.allow_build = False
                if self.mode == 'kv_graph':
                    self.bank.native.allow_build = False
        self.outputs = 0
        from avh.streaming.prepare import ArrivalPreparer

        def prepare(index):
            with torch.inference_mode():
                return self.build(self.rows[index], self.path.parent, self.tokenizer)

        self.prepared_server = None
        self.reservation_mode = False
        if cfg.get('prepared_channel') is not None:
            from avh.streaming.prepared import ReservablePreparer, PreparedServer
            self.reservation_mode = cfg['prepared_channel'].get('reservation', True)
            self.preparer = (ReservablePreparer(prepare, self.out/'prepared_worker.jsonl', cfg['prepared_channel']['identity'])
                             if self.reservation_mode else ArrivalPreparer(prepare))
            self.prepared_server = PreparedServer(self.preparer, cfg['prepared_channel'])
        else:
            self.preparer = ArrivalPreparer(prepare)
        self.results = (self.out/'worker_outputs.jsonl').open('w')
        (self.out/'worker_setup.json').write_text(json.dumps(dict(
            mode=self.mode, prompt_mode=self.prompt_mode, execution_context=execution_context,
            frames=len(self.rows), native_reference_frames=len(self.references),
            cpu_input_source=cpu_source, frames_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
            image_sha256={row['image']: self.file_hash(self.path.parent/row['image']) for row in self.rows},
            model_config_sha256=self.file_hash(native.CONFIG),
            upstream_head=subprocess.check_output(['git', '-C', str(native.UPSTREAM), 'rev-parse', 'HEAD']).decode().strip(),
            upstream_status=subprocess.check_output(['git', '-C', str(native.UPSTREAM), 'status', '--porcelain']).decode(),
            base_model_path=str(native.BASE),
            checkpoint_sha256=self.file_hash(native.CHECKPOINT), torch=torch.__version__,
            device=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
            graph_shapes=[] if self.mode == 'native' else [str(k) for k in (
                self.bank.graphs if self.mode == 'kv_graph' else self.bank.packs)],
            qualification='development exact screen only; no task-quality qualification'), indent=2)+'\n')

    @staticmethod
    def file_hash(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()

    def serialize(self, value):
        torch = self.torch
        if torch.is_tensor(value):
            return value.detach().cpu().tolist()
        if isinstance(value, (list, tuple)):
            return [self.serialize(x) for x in value]
        if isinstance(value, dict):
            return {k: self.serialize(v) for k, v in value.items()}
        return value

    def install_cached(self):
        import types
        from simlingo_interference_probe import install_lora, install_position
        from strong_projection import install
        from strong_baseline_probe import capture
        import simlingo_fixed_modules as fixed
        from simlingo_kv_probe import CachedForward
        from transformers.models.qwen2 import modeling_qwen2 as qwen
        torch = self.torch
        install_lora(self.model)
        self.position_owner = install_position(self.model)
        self.projection_owner = install(self.model, 'packed', self.stream)
        llm = self.model.language_model
        head = llm.model.base_model.model.lm_head
        head.forward = types.MethodType(lambda module, x: x.new_empty((*x.shape[:-1], 0)), head)
        fixed.capture = capture
        if self.mode == 'kv_graph':
            self.bank = CachedForward(llm, 'fixed_graph_language')
            self.bank.native = fixed.LanguageGraphs(self.model, self.stream)
        else:
            self.bank = fixed.LanguageGraphs(self.model, self.stream)
        llm.forward = self.bank
        greedy = llm.greedy_sample

        def generated(*args, **kwargs):
            if self.mode == 'kv_graph':
                self.bank.reset()
            else:
                self.bank.calls = []
            value = greedy(*args, **kwargs)
            if self.mode == 'kv_graph':
                self.bank.generation = False
            return value

        llm.greedy_sample = generated
        original_flash = qwen._flash_attention_forward

        def unpadded_flash(*args, **kwargs):
            kwargs['position_ids'] = None
            return original_flash(*args, **kwargs)

        qwen._flash_attention_forward = unpadded_flash
        self.encoder = self.model.vision_model.image_encoder.model
        extract = self.encoder.extract_feature
        example = self.build(self.rows[0], self.path.parent, self.tokenizer)
        self.pixels = example.camera_images.reshape(-1, 3, 448, 448).cuda()
        self.vision = capture(lambda: extract(self.pixels), self.stream)
        self.encoder.extract_feature = lambda x: self.vision['output']

    def predict(self, item):
        torch = self.torch
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            if self.mode != 'native':
                self.pixels.copy_(item.camera_images.reshape_as(self.pixels))
                self.vision['graph'].replay()
            result = self.model(item)
        self.stream.synchronize()
        return result

    def process_frame(self, frame):
        torch = self.torch
        i = frame['frame_id']
        with torch.inference_mode():
            request_started = clock.now_ns()
            if self.reservation_mode:
                cpu, begin, prepared = self.preparer.consume(i, frame['extras']['streaming_prepared_v1'])
            elif self.cpu_policy == 'arrival_prefetch':
                if self.prepared_server is None:
                    self.preparer.start(**frame['extras']['streaming_development_v1'])
                cpu, begin, prepared = self.preparer.take(i)
            else:
                cpu, begin, prepared = self.preparer.compute(i)
            pin_start = clock.now_ns()
            cpu = self.tree(cpu, lambda x: x.pin_memory())
            pinned = clock.now_ns()
            item = self.tree(cpu, lambda x: x.cuda(non_blocking=True))
            torch.cuda.current_stream().synchronize()
            uploaded = clock.now_ns()
            result = self.serialize(self.predict(item))
            finished = clock.now_ns()
        exact = fingerprint(result) == self.references[i]
        if not exact:
            raise ValueError('steady-state output differs from native reference')
        calls = self.counter.snapshot()
        if calls != self.reference_calls[i]:
            raise ValueError('steady-state call count differs from native')
        self.outputs += 1
        timing = dict(request_started_ns=request_started, cpu_start_ns=begin,
                      prepared_ns=prepared, pin_start_ns=pin_start, pinned_ns=pinned,
                      h2d_ready_ns=uploaded, result_ready_ns=finished)
        self.results.write(json.dumps(dict(frame_id=i, timing=timing, exact=exact, calls=calls))+'\n')
        self.results.flush()
        if len(result[0]) != 1 or len(result[1]) != 1:
            raise ValueError('streaming export requires batch=1 trajectories')
        return dict(trajectory=result[0][0],
                    aux=dict(route=result[1][0], language=result[2], timing=timing, calls=calls, native_exact=exact,
                             qualification='development_reference_only'))

    def teardown(self):
        if self.prepared_server is not None:
            self.prepared_server.close()
        else:
            self.preparer.close()
        self.results.close()
        torch = self.torch
        (self.out/'worker_complete.json').write_text(json.dumps(dict(
            outputs=self.outputs, all_delivered_outputs_native_exact=True,
            cpu_policy=self.cpu_policy, prepared=self.preparer.produced,
            overwritten=self.preparer.overwritten, fallbacks=self.preparer.fallbacks,
            allocated_bytes=torch.cuda.memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated()))+'\n')
