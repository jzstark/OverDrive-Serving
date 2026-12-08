"""FlashDrive backend (Alpamayo): separates the history update from the trajectory.

ops: ingest (prefill the frame into the windowed KV history), generate (reasoning
and the action head on that history; does not advance it), advance (shift the
streaming KV window). `run` is the original full call.

The backend ships the two history-boundary repairs that separating the update
from generation exposed in FlashDrive: the trajectory-start forward reads only
the valid KV prefix, and a stop token past the cached length is prefilled before
the action head (paper §5.1). Every plan, including full processing, runs on
this repaired build.
"""
import functools
import importlib.util
import random
import time
import types
from pathlib import Path

from ..backend import Backend
from ..program import Output

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / 'runs/streaming/flashdrive_source_26265174'
MODEL = 'z-lab/Alpamayo-1.5-10B'
SEED = 2711


class _Ingested(Exception):
    pass


def _set_seed(value):
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _valid_traj_forward(self, input_ids, position_ids, cache_position):
    """Repair 1: isolate the current prefix from invalid StaticCache suffix slots."""
    import torch

    def forward(buffers):
        indices = torch.arange(self.max_cache_len, device=buffers['cache_position'].device)
        mask = torch.where(indices[None, None, None, :] <= buffers['cache_position'].reshape(1, 1, 1, 1),
                           0.0, torch.finfo(torch.float32).min)
        return self.vlm.model.language_model(
            input_ids=buffers['input_ids'], position_ids=buffers['position_ids'],
            past_key_values=self._past_key_values, cache_position=buffers['cache_position'],
            attention_mask=mask, use_cache=True).last_hidden_state
    self._compiled_step('dflash_traj_forward', dict(input_ids=input_ids, position_ids=position_ids,
                                                    cache_position=cache_position), forward)


def _install_complete_prefix(model):
    """Repair 2: prefill an uncached stop-token suffix before the trajectory-start forward."""
    original = model._dflash_decode_loop

    def decode(**kwargs):
        ids, current, cached = original(**kwargs)
        if not cached and current < ids.shape[1]:
            import torch
            for position in range(current, ids.shape[1]):
                model._dflash_traj_forward(ids[:, position:position + 1], kwargs['position_ids'],
                                           torch.tensor([position], device=ids.device, dtype=torch.long))
            current = ids.shape[1]
        return ids, current, cached
    model._dflash_decode_loop = decode


class FlashDrive(Backend):
    name = 'flashdrive'
    ops = frozenset({'ingest', 'generate', 'advance'})
    python = str(SOURCE / '.venv/bin/python')
    env = dict(HF_HUB_OFFLINE='1',
               HF_HUB_CACHE=str(REPO / 'runs/streaming/flashdrive_weights_20261027'),
               TORCHINDUCTOR_CACHE_DIR=str(REPO / 'runs/streaming/history_retention_20261107/cache/inductor'),
               TRITON_CACHE_DIR=str(REPO / 'runs/streaming/history_retention_20261107/cache/triton'),
               MAX_JOBS='4')
    settings = {'unused': (0, 1)}  # slice away unconsumed historical image blocks
    unused_stages = frozenset({'prepare_discarded_streaming_images'})

    # ---------- worker side ----------
    def start(self, program, theta):
        import torch
        spec = importlib.util.spec_from_file_location('flashdrive_infer', SOURCE / 'scripts/infer.py')
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        self.torch, self.official = torch, official
        self.slice_window = bool(theta.get('unused', 0))
        _set_seed(SEED)
        model = official.flashdrive.from_pretrained(MODEL)
        self.model = model
        self.helper = official.load_helper(MODEL)
        self.processor = self.helper.get_processor(model.tokenizer)
        self.vision = [self.processor.tokenizer.convert_tokens_to_ids(t)
                       for t in ('<|vision_start|>', '<|vision_end|>')]
        self.sample = functools.partial(
            model.sample_trajectories_streaming, max_new_tokens=128, num_traj_samples=1,
            temperature=.6, top_p=.98, return_extra=True,
            diffusion_kwargs=dict(inference_step=8, cache_steps=[3, 4, 5, 6], int_method='euler_with_cache'))
        if 'ingest' in self.ops:
            model._dflash_traj_forward = types.MethodType(_valid_traj_forward, model)
            _install_complete_prefix(model)
            self.original_generate, self.original_prefill = model._dflash_generate, model._dflash_prefill
            self.capture = self.resume = False
            self.pending = None
            model._dflash_generate = self._capture_generate
            model._dflash_prefill = self._prefill
        self.first = True
        self.saved = None

    def _ctx(self):
        import contextlib
        stack = contextlib.ExitStack()
        stack.enter_context(self.torch.inference_mode())
        stack.enter_context(self.torch.autocast('cuda', dtype=self.torch.bfloat16))
        return stack

    def _prefill(self, **kwargs):
        return self.pending['prefill'] if self.resume else self.original_prefill(**kwargs)

    def _capture_generate(self, **kwargs):
        if not self.capture:
            return self.original_generate(**kwargs)
        fields = ('inputs_embeds', 'position_ids', 'cache_position', 'visual_pos_masks',
                  'deepstack_image_embeds', 'streaming_attention_mask')
        result = self.original_prefill(**{k: kwargs[k] for k in fields})
        self.pending.update(arguments=kwargs, prefill=result)
        raise _Ingested()

    def prepare(self, request):
        """CPU part: chat template, tokenization and the streaming-window conversion."""
        window = request.payload
        frames = window['frames']
        # The released streaming conversion strips all labels before each kept
        # vision block, plus the pixel patches of the first three images per view.
        # Process only the retained images; window zero initializes the full KV.
        sliced = self.slice_window and not self.first and tuple(frames.shape[:2]) == (4, 4)
        if sliced:
            messages = self.helper.create_message(frames[:, -1], camera_indices=window['camera_indices'],
                                                  num_frames_per_camera=1)
        else:
            messages = self.helper.create_message(frames.flatten(0, 1), camera_indices=window['camera_indices'])
        tokens = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                                    continue_final_message=True, return_dict=True,
                                                    return_tensors='pt')
        data = dict(tokenized_data=dict(tokens), **{k: window[k] for k in
                    ('ego_history_xyz', 'ego_history_rot', 'ego_future_xyz', 'ego_future_rot')})
        if not self.first:
            data = self.official.convert_to_streaming_window(
                data, *self.vision, num_frames_per_view=1 if sliced else 4)
        self.first = False
        return dict(index=window['index'], data=data)

    def _device(self, prepared):
        _set_seed(SEED + prepared['index'])
        return self.helper.to_device(prepared['data'], 'cuda')

    def _output(self, result, start):
        xyz, rot, extra = result if result is not None else (None, None, None)   # warm-up windows yield none
        self.torch.cuda.synchronize()
        text = str(extra['cot'][0][0][0]) if extra and extra.get('cot') is not None else ''
        return Output(tokens=[], text=text, engine_ms=(time.perf_counter() - start) * 1000,
                      data=dict(xyz=xyz.cpu().tolist(), rot=rot.cpu().tolist()) if xyz is not None else {})

    def run(self, request):
        """The original full call: update history and compute the trajectory."""
        start = time.perf_counter()
        with self._ctx():
            return self._output(self.sample(data=self._device(request)), start)

    def ingest(self, request):
        assert self.pending is None, 'previous frame not advanced'
        with self._ctx():
            self.pending = dict(data=self._device(request))
            self.capture = True
            try:
                self.sample(data=self.pending['data'])
            except _Ingested:
                pass
            finally:
                self.capture = False
            self.torch.cuda.synchronize()
        assert 'prefill' in self.pending

    def generate(self):
        from flashdrive._base import replace_padding_after_eos
        start = time.perf_counter()
        model = self.model
        with self._ctx():
            self.resume = True
            try:
                ids = self.original_generate(**self.pending['arguments'])
            finally:
                self.resume = False
            ids = replace_padding_after_eos(token_ids=ids, eos_token_id=model.traj_start_token_id,
                                            pad_token_id=model.tokenizer.pad_token_id)
            begin = model._find_traj_start_positions(ids)
            length = self.pending['arguments']['input_ids'].shape[1]
            data = self.pending['data']
            result = model._sample_actions_and_format(
                action_start_pos=model.prefill_seq_length + (begin - length) + 1,
                num_traj_samples=1, num_traj_sets=1, ego_history_xyz=data['ego_history_xyz'],
                ego_history_rot=data['ego_history_rot'], output_ids=ids, return_extra=True,
                diffusion_kwargs=dict(inference_step=8, cache_steps=[3, 4, 5, 6], int_method='euler_with_cache'))
            return self._output(result, start)

    def advance(self):
        with self._ctx():
            self.model._shift_streaming_kv_cache()
            self.torch.cuda.synchronize()
        self.pending = None

    def mark(self):
        self.saved = [(x.keys.cpu().clone(), x.values.cpu().clone()) for x in self.model._past_key_values.layers]

    def reset(self):
        if self.saved is None:
            return
        with self.torch.inference_mode():
            for layer, (k, v) in zip(self.model._past_key_values.layers, self.saved):
                layer.keys.copy_(k)
                layer.values.copy_(v)
        self.torch.cuda.synchronize()
        self.pending = None

    def installed(self):
        cfg = getattr(self.model, 'config', None)
        repairs = ['valid_kv_prefix', 'complete_trajectory_prefix'] if 'ingest' in self.ops else []
        return dict(model=MODEL, streaming_window_slice=self.slice_window, repairs=repairs,
                    dtype=str(next(self.model.parameters()).dtype),
                    parameters=sum(p.numel() for p in self.model.parameters()),
                    config=type(cfg).__name__ if cfg is not None else None)

    def build(self):
        import torch
        return dict(torch=torch.__version__, flashdrive=str(SOURCE.name))


class ReleasedFlashDrive(FlashDrive):
    """Released model and its full-call interface, with the same CPU request choices."""
    name = 'flashdrive-released'
    ops = frozenset({'run'})
