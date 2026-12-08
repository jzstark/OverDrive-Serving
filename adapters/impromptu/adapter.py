"""Single-sample HF adapter for Impromptu-VLA.

The upstream scripts are offline batched vLLM/SGLang entry points.  This adapter
uses the same released prompt rows with one request at a time, so the harness can
measure an online-like replay without reusing batch=128 semantics.
"""

import hashlib
import io
import json
import re
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria

from avh_sdk import get as get_recorder
from avh_sdk.adapter import WorkloadAdapter

from .golden import (CONTRACT_VERSION, IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS,
                     UpstreamInputContract)


DEFAULT_MODEL = Path("~/overdrive_data/checkpoints/impromptu/3B_AD_finetune").expanduser()
DEFAULT_PROCESSOR = Path("~/overdrive_data/checkpoints/qwen2.5-vl-3b").expanduser()
COORDINATE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def parse_trajectory(text):
    """Parse the released ``[x, y]`` planning representation without fabricating points."""
    return [[float(x), float(y)] for x, y in COORDINATE.findall(text)]


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _FirstOutput(StoppingCriteria):
    def __init__(self, recorder, frame_id, request_id, resource_sample=None, sample_every=8):
        self.recorder = recorder
        self.frame_id = frame_id
        self.request_id = request_id
        self.fired = False
        self.resource_sample = resource_sample
        self.sample_every = sample_every
        self.steps = 0

    def __call__(self, input_ids, scores, **kwargs):
        self.steps += 1
        if not self.fired:
            self.fired = True
            self.recorder.frame_lifecycle(
                "first_output", self.frame_id, request_id=self.request_id,
                payload={"kind": "generated_token"},
            )
        if self.resource_sample and (self.steps == 1 or self.steps % self.sample_every == 0):
            self.resource_sample(input_ids, self.steps)
        return False


class ImpromptuAdapter(WorkloadAdapter):
    def __init__(self):
        self.model = None
        self.processor = None
        self.device = None
        self.stream = None
        self.max_new_tokens = 128
        self.enable_l2 = False
        self.similarity_only_visual = False
        self.report_cache = False
        self.f2_resource_probe = False
        self.f2_kv_sample_every = 8
        self._kv_bytes_per_token = None
        self._prepared = {}
        self._prepared_lock = threading.Lock()
        self._active = None
        self._prefill_seen = False
        self._hook_contexts = []
        self._hooks = []
        self._visual_tokens = None
        self._image_grid = None
        self._previous_visual = None
        self._previous_scene = None
        self._kv_tokens = {}
        self._previous_kv = {}
        self._previous_kv_scene = None
        self._previous_kv_positions = None
        self._prefill_token_count = None
        self.input_contract = None
        # M2 functional-replay spike.  This is deliberately opt-in and only reuses a
        # same-grid visual-token tensor from the immediately preceding frame/scene.
        # It bypasses visual.forward, then still executes project + language forward.
        self.reuse_visual_tokens = False
        self.static_prefix_hoisting = False
        self.static_prefix_tokens = []
        self.static_prefix_suffix_tokens = None
        self._visual_forward_original = None
        self._functional_reuse_active = False

    def setup(self, cfg):
        rec = get_recorder()
        from transformers.utils import logging as _hf_logging
        _hf_logging.set_verbosity_error()   # D70：抑制每帧 generate 的 warning 类日志（noise；真修复=executor 排空 stderr）
        model_path = Path(cfg.get("model_path", DEFAULT_MODEL)).expanduser()
        processor_path = Path(cfg.get("processor_path", DEFAULT_PROCESSOR)).expanduser()
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError("Impromptu model config 不存在: %s" % model_path)
        if not (processor_path / "config.json").is_file():
            raise FileNotFoundError("Qwen processor config 不存在: %s" % processor_path)
        self.max_new_tokens = int(cfg.get("max_new_tokens", self.max_new_tokens))
        self.enable_l2 = bool(cfg.get("enable_l2", False))
        self.report_cache = bool(cfg.get("report_cache", False))
        self.f2_resource_probe = bool(cfg.get("f2_resource_probe", False))
        self.f2_kv_sample_every = int(cfg.get("f2_kv_sample_every", self.f2_kv_sample_every))
        if self.f2_resource_probe and not self.report_cache:
            raise RuntimeError("f2_resource_probe 需要 report_cache=true（逻辑 KV 配置）")
        if self.f2_resource_probe and self.f2_kv_sample_every < 1:
            raise ValueError("f2_kv_sample_every 必须为正整数")
        self.reuse_visual_tokens = bool(cfg.get("reuse_visual_tokens", False))
        hoisting = cfg.get("static_prefix_hoisting") or {}
        self.static_prefix_hoisting = bool(hoisting.get("enabled", False))
        self.static_prefix_tokens = []
        self.static_prefix_suffix_tokens = None
        if self.static_prefix_hoisting:
            token_path = Path(hoisting.get("token_file", "")).expanduser()
            if not token_path.is_file():
                raise FileNotFoundError("static_prefix_hoisting token_file 不存在: %s" % token_path)
            expected_sha = hoisting.get("token_file_sha256")
            if not expected_sha or _file_hash(token_path) != expected_sha:
                raise RuntimeError("static_prefix_hoisting token_file SHA 不符")
            doc = json.loads(token_path.read_text(encoding="utf-8"))
            tokens = doc.get("token_ids")
            if (doc.get("schema") != "m6_d91_static_output_prefix_v1"
                    or not isinstance(tokens, list) or not tokens
                    or any(not isinstance(token, int) for token in tokens)):
                raise ValueError("static_prefix_hoisting token_file 格式非法")
            if int(hoisting.get("prefix_token_count", -1)) != len(tokens):
                raise ValueError("static_prefix_hoisting prefix_token_count 不符")
            suffix = int(hoisting.get("suffix_max_new_tokens", -1))
            if suffix < 1 or suffix + len(tokens) != self.max_new_tokens:
                raise ValueError("static_prefix_hoisting suffix token budget 必须精确补足 max_new_tokens")
            if self.reuse_visual_tokens:
                raise ValueError("static_prefix_hoisting 不可与 visual reuse 组合")
            self.static_prefix_tokens = tokens
            self.static_prefix_suffix_tokens = suffix
        # D85：visual-encoder-only similarity 窄路径（三层闸最内层由 adapter_cfg 承载）。
        # 该路径要求 L2 tap 开、functional-reuse 关——冲突配置在 setup 处 fail-closed。
        self.similarity_only_visual = bool(cfg.get("similarity_only_visual", False))
        if self.static_prefix_hoisting and self.similarity_only_visual:
            raise ValueError("static_prefix_hoisting 不可与 visual-only 路径组合")
        if self.similarity_only_visual:
            if not self.enable_l2:
                raise RuntimeError("similarity_only_visual 需要 enable_l2=true（visual tap 载体）")
            if self.reuse_visual_tokens:
                raise RuntimeError("similarity_only_visual 禁止 reuse_visual_tokens")
        self.device = torch.device(cfg.get("device", "cuda:0"))
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Impromptu HF adapter 需要可见 CUDA device")

        # The fine-tune config names an image processor unsupported by Transformers 4.52.3.
        # The compatible base processor is explicitly pinned and recorded, never silently inferred.
        self.processor = AutoProcessor.from_pretrained(
            processor_path, use_fast=False, local_files_only=True,
        )
        # D70：显式 pad_token_id（=eos）——transformers 本就隐式如此，输出逐位不变，仅消除
        # 每帧 "Setting pad_token_id to eos_token_id" 的 stderr 警告（是填满无人排空 pipe 的触发源）。
        _tok = self.processor.tokenizer
        self._pad_token_id = _tok.pad_token_id if _tok.pad_token_id is not None else _tok.eos_token_id
        self.input_contract = UpstreamInputContract(self.processor)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, local_files_only=True,
        ).to(self.device).eval()
        self.stream = torch.cuda.current_stream(self.device)
        if self.reuse_visual_tokens:
            self._install_visual_reuse()
        self._install_stage_hooks()
        if self.report_cache:
            self._emit_cache_config(rec)
        rec.emit("counter", payload={
            "name": "impromptu_provenance", "value": 1,
            "model_path": str(model_path), "model_config_sha256": _file_hash(model_path / "config.json"),
            "processor_path": str(processor_path),
            "processor_config_sha256": _file_hash(processor_path / "config.json"),
            "processor_use_fast": False, "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "device": str(self.device),
            "greedy": True, "max_new_tokens": self.max_new_tokens, "l2_enabled": self.enable_l2,
            "functional_replay": self.reuse_visual_tokens,
            "static_prefix_hoisting": self.static_prefix_hoisting,
            "static_prefix_token_count": len(self.static_prefix_tokens) if self.static_prefix_hoisting else None,
            "static_prefix_suffix_max_new_tokens": self.static_prefix_suffix_tokens,
            "similarity_only_visual": self.similarity_only_visual,
            "f2_resource_probe": self.f2_resource_probe,
            "f2_kv_sample_every": self.f2_kv_sample_every if self.f2_resource_probe else None,
            "input_contract": CONTRACT_VERSION, "image_max_pixels": IMAGE_MAX_PIXELS,
            "image_min_pixels": IMAGE_MIN_PIXELS,
        })

    def prepare(self, frame_id, paths):
        if len(paths) != 1:
            raise ValueError("Impromptu 每帧必须正好一个 CAM_FRONT path")
        path = paths[0]
        rec = get_recorder()
        with rec.span("replay_io", frame_id=frame_id,
                      payload={"io_source": "unknown", "path": path}):
            payload = Path(path).read_bytes()
        with self._prepared_lock:
            self._prepared[frame_id] = payload

    @contextmanager
    def _host_stage(self, stage, frame_id, request_id, scene_id):
        rec = get_recorder()
        instance = rec.new_stage_instance_id()
        common = {"frame_id": frame_id, "request_id": request_id, "scene_id": scene_id}
        rec.stage_lifecycle("created", stage, instance, resource_class="cpu", **common)
        rec.stage_lifecycle("ready", stage, instance, resource_class="cpu", **common)
        rec.stage_lifecycle("started", stage, instance, resource_class="cpu", **common)
        try:
            with rec.span(stage, **common):
                yield
        finally:
            rec.stage_lifecycle("completed", stage, instance, resource_class="cpu", **common)

    def process_frame(self, frame):
        if self.similarity_only_visual:
            return self._process_frame_visual_only(frame)
        rec = get_recorder()
        frame_id = frame["frame_id"]
        request_id = frame["_avh_request_id"]
        scene_id = frame["scene_id"]
        self._active = {"frame_id": frame_id, "request_id": request_id, "scene_id": scene_id}
        self._prefill_seen = False
        self._visual_tokens = None
        self._image_grid = None
        self._kv_tokens = {}
        try:
            image = self._decode_image(frame)
            inputs = self._preprocess(frame, image)
            original_prefill_tokens = int(inputs.input_ids.shape[1])
            if self.static_prefix_hoisting:
                if frame["extras"].get("static_prefix_hoisting") is not True:
                    raise ValueError("static_prefix_hoisting 路径要求 frame extras gate")
                prefix = torch.tensor(self.static_prefix_tokens, dtype=inputs.input_ids.dtype,
                                      device=inputs.input_ids.device).unsqueeze(0)
                inputs["input_ids"] = torch.cat([inputs.input_ids, prefix], dim=1)
                if "attention_mask" in inputs:
                    inputs["attention_mask"] = torch.cat([
                        inputs.attention_mask,
                        torch.ones_like(prefix, dtype=inputs.attention_mask.dtype),
                    ], dim=1)
            self._functional_reuse_active = bool(
                self.reuse_visual_tokens and self._previous_scene == scene_id
                and self._previous_visual is not None and self._image_grid == getattr(self, "_previous_image_grid", None)
            )
            prefill_tokens = int(inputs.input_ids.shape[1])
            if self.report_cache:
                self._kv_alloc(rec, request_id, frame_id, prefill_tokens)
            self._emit_f2_resource_sample(
                rec, frame_id, request_id, scene_id, "prefill_input", prefill_tokens, 0)
            stopping = _FirstOutput(
                rec, frame_id, request_id,
                resource_sample=lambda ids, step: self._emit_f2_resource_sample(
                    rec, frame_id, request_id, scene_id, "decode_step", int(ids.shape[1]), step),
                sample_every=self.f2_kv_sample_every,
            )
            with torch.inference_mode():
                generation_budget = (self.static_prefix_suffix_tokens
                                     if self.static_prefix_hoisting else self.max_new_tokens)
                generated = self.model.generate(
                    **inputs, do_sample=False, max_new_tokens=generation_budget,
                    pad_token_id=self._pad_token_id,
                    stopping_criteria=[stopping],
                )
            if self.report_cache:
                self._kv_free_and_cache(rec, request_id, frame_id, scene_id,
                                        prefill_tokens, int(generated.shape[1]))
            self._emit_f2_resource_sample(
                rec, frame_id, request_id, scene_id, "decode_complete",
                int(generated.shape[1]), int(generated.shape[1]) - prefill_tokens)
            if not stopping.fired:
                # Empty generation is still an observable boundary, not a missing lifecycle event.
                rec.frame_lifecycle("first_output", frame_id, request_id=request_id,
                                    payload={"kind": "empty_generation"})
            rec.frame_lifecycle("output_ready", frame_id, request_id=request_id)
            text = self.processor.batch_decode(
                generated[:, original_prefill_tokens:], skip_special_tokens=True,
            )[0]
            with self._host_stage("postprocess", frame_id, request_id, scene_id):
                trajectory = parse_trajectory(text)
                output = {
                    "text": text, "trajectory": trajectory,
                    "aux": {"sample_id": frame["extras"].get("sample_id"),
                            "source_row_index": frame["extras"].get("source_row_index")},
                }
                rec.write_artifact(
                    "frame_output", json.dumps(output, ensure_ascii=False).encode("utf-8"),
                    metadata={"format": "impromptu_planning_v1"}, event_type="frame_output_ref",
                    frame_id=frame_id, request_id=request_id, scene_id=scene_id,
                )
            if self.enable_l2:
                self._emit_visual_l2(frame, inputs)
                self._emit_kv_l2(frame, inputs)
            elif self._visual_tokens is not None:
                self._previous_visual = self._visual_tokens.detach()
                self._previous_scene = frame["scene_id"]
                self._previous_image_grid = self._image_grid
            rec.resolve_cuda_spans(block=False)
            return output
        finally:
            self._functional_reuse_active = False
            self._active = None

    # ---- D85 visual-encoder-only similarity 窄路径 -----------------------------
    # 冻结 stream `impromptu/sweeps`（purpose=similarity_only）无 prompt/target，与 full
    # language adapter 合约不相交；此路径只跑 released `model.visual(...)`，复用现有
    # visual_output/visual_cosine tap，不进 language/KV/trajectory，不产精度输出。三层闸：
    # manifest(adapter_cfg.similarity_only_visual) + freeze/validator(stream purpose + 全帧
    # extras.similarity_only) + 本帧 extras.similarity_only。setup 已保证 enable_l2/非 reuse。
    def _preprocess_visual_only(self, frame, image):
        with self._host_stage("preprocess", frame["frame_id"], frame["_avh_request_id"],
                              frame["scene_id"]):
            # Qwen's combined processor requires a text list even when only an
            # image is supplied.  Calling its image sub-processor avoids that
            # language/tokenizer path entirely and yields exactly the two
            # tensors consumed by model.visual.
            inputs = self.processor.image_processor(images=[image], return_tensors="pt").to(self.device)
        self._image_grid = inputs.image_grid_thw.detach().cpu().tolist()
        return inputs

    def _process_frame_visual_only(self, frame):
        rec = get_recorder()
        frame_id = frame["frame_id"]
        request_id = frame["_avh_request_id"]
        scene_id = frame["scene_id"]
        # 三层闸最内层 + 路径前置条件（fail-closed，模型调用前）。
        if frame["extras"].get("similarity_only") is not True:
            raise ValueError("similarity_only_visual 路径要求 frame extras.similarity_only==true")
        if not self.enable_l2:
            raise RuntimeError("similarity_only_visual 路径要求 enable_l2=true")
        if self.reuse_visual_tokens:
            raise RuntimeError("similarity_only_visual 路径禁止 reuse_visual_tokens")
        self._active = {"frame_id": frame_id, "request_id": request_id, "scene_id": scene_id}
        self._prefill_seen = False
        self._visual_tokens = None
        self._image_grid = None
        self._kv_tokens = {}
        try:
            image = self._decode_image(frame)
            inputs = self._preprocess_visual_only(frame, image)
            with torch.inference_mode():
                # 复刻 released get_image_features 的视觉前向；forward hook 捕获 _visual_tokens。
                pixel_values = inputs.pixel_values.type(self.model.visual.dtype)
                self.model.visual(pixel_values, grid_thw=inputs.image_grid_thw)
            rec.frame_lifecycle("first_output", frame_id, request_id=request_id,
                                payload={"kind": "visual_embedding_ready"})
            rec.frame_lifecycle("output_ready", frame_id, request_id=request_id)
            with self._host_stage("postprocess", frame_id, request_id, scene_id):
                output = {"similarity_only_no_accuracy_claim": True,
                          "aux": {"nuScenes_filename": frame["extras"].get("nuScenes_filename")}}
                rec.write_artifact(
                    "frame_output", json.dumps(output, ensure_ascii=False).encode("utf-8"),
                    metadata={"format": "impromptu_visual_similarity_only_v1"},
                    event_type="frame_output_ref",
                    frame_id=frame_id, request_id=request_id, scene_id=scene_id,
                )
            self._emit_visual_l2(frame, inputs)
            rec.resolve_cuda_spans(block=False)
            return output
        finally:
            self._active = None

    # ---- cache / KV lifecycle 最小插桩（M1b 验收④）------------------------
    # HF 单请求 baseline：每帧独立 generate，**无跨请求 prefix/multimodal cache**。
    # 诚实上报（不伪造一个隐含 cache 存在的 0% 命中率）：cross_request_reuse=false，
    # 每帧 prefill 全部为 miss。请求内 KV cache 存在，作 per-request object 生命周期。
    # vLLM/SGLang adapter 上线时，同一 cache_event/object_state 承载引擎真实命中数据。

    def _emit_cache_config(self, rec):
        cfg = self.model.config
        n_layers = int(getattr(cfg, "num_hidden_layers"))
        n_kv = int(getattr(cfg, "num_key_value_heads"))
        head_dim = getattr(cfg, "head_dim", None)
        if head_dim is None:
            head_dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)
        head_dim = int(head_dim)
        dtype_bytes = 2  # bfloat16 KV
        self._kv_bytes_per_token = 2 * n_layers * n_kv * head_dim * dtype_bytes  # k+v
        rec.emit("counter", payload={
            "name": "cache_config", "value": 1, "backend": "hf",
            "prefix_cache": "none", "multimodal_cache": "none",
            "cross_request_reuse": False, "intra_request_kv": True,
            "kv_bytes_per_token": self._kv_bytes_per_token,
            "kv_layers": n_layers, "kv_heads": n_kv, "kv_head_dim": head_dim,
            "note": "HF 逐请求独立 generate，无跨请求 prefix/multimodal cache",
        })

    def _kv_object_id(self, request_id):
        return "kv_req_%s" % request_id

    def _emit_f2_resource_sample(self, rec, frame_id, request_id, scene_id, kind,
                                 sequence_tokens, decode_step):
        """D88 opt-in, asynchronous memory snapshots for one observed-only profile.

        These are allocator counters, not a claim that allocation equals KV residency.
        ``logical_kv_bytes`` is separately calculated from the frozen model config.
        The function deliberately avoids ``torch.cuda.synchronize()`` so it cannot
        turn the diagnostic into a timing barrier.
        """
        if not self.f2_resource_probe:
            return
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        rec.emit("counter", frame_id=frame_id, request_id=request_id, scene_id=scene_id,
                 payload={
                     "name": "f2_kv_memory_sample", "value": 1,
                     "schema": "f2_kv_memory_sample_v1", "kind": kind,
                     "sequence_tokens": int(sequence_tokens), "decode_step": int(decode_step),
                     "logical_kv_bytes": int(sequence_tokens) * self._kv_bytes_per_token,
                     "allocated_bytes": int(torch.cuda.memory_allocated(self.device)),
                     "reserved_bytes": int(torch.cuda.memory_reserved(self.device)),
                     "max_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)),
                     "free_bytes": int(free_bytes), "total_bytes": int(total_bytes),
                     "sample_every_decode_steps": self.f2_kv_sample_every,
                     "note": "allocator snapshot; no cuda synchronize; logical KV is config-derived",
                 })

    def _kv_alloc(self, rec, request_id, frame_id, prefill_tokens):
        rec.object_state(self._kv_object_id(request_id), "kv", "gpu_hbm", "allocate",
                         logical_bytes=prefill_tokens * self._kv_bytes_per_token,
                         frame_id=frame_id, request_id=request_id)

    def _kv_free_and_cache(self, rec, request_id, frame_id, scene_id, prefill_tokens, total_tokens):
        oid = self._kv_object_id(request_id)
        rec.object_state(oid, "kv", "gpu_hbm", "resident",
                         logical_bytes=total_tokens * self._kv_bytes_per_token,
                         frame_id=frame_id, request_id=request_id)
        rec.object_state(oid, "kv", "gpu_hbm", "free",
                         frame_id=frame_id, request_id=request_id)
        # prefix cache 命中/未命中：HF 基线无跨请求复用，prefill 全部为 miss。
        rec.emit("counter", frame_id=frame_id, request_id=request_id, scene_id=scene_id,
                 payload={"name": "cache_event", "value": 1, "backend": "hf",
                          "prefill_tokens": prefill_tokens,
                          "decode_tokens": total_tokens - prefill_tokens,
                          "cached_tokens": 0, "hit_tokens": 0, "miss_tokens": prefill_tokens})

    def _decode_image(self, frame):
        frame_id = frame["frame_id"]
        with self._prepared_lock:
            payload = self._prepared.pop(frame_id, None)
        if payload is None:
            get_recorder().replay_not_ready(frame_id, payload={"reason": "prepare_cache_miss"})
            self.prepare(frame_id, [frame["sensor_refs"][0]["path"]])
            with self._prepared_lock:
                payload = self._prepared.pop(frame_id)
        with self._host_stage("sensor_ingest", frame_id, frame["_avh_request_id"],
                              frame["scene_id"]):
            return Image.open(io.BytesIO(payload)).convert("RGB")

    def _preprocess(self, frame, image):
        prompt = frame["extras"].get("prompt")
        target_text = frame["extras"].get("target_text")
        if not prompt:
            raise ValueError("realtime Impromptu frame 缺少原始 user prompt")
        if target_text is None:
            raise ValueError("realtime Impromptu frame 缺少 golden input 所需 target_text")
        canonical = self.input_contract.canonical(prompt, target_text, image)
        with self._host_stage("preprocess", frame["frame_id"], frame["_avh_request_id"],
                              frame["scene_id"]):
            chat = self.processor.tokenizer.decode(
                canonical["input_ids"], skip_special_tokens=False,
            )
            inputs = self.processor(text=[chat], images=[canonical["image"]], padding=True,
                                    return_tensors="pt").to(self.device)
        self.input_contract.validate_hf_ids(inputs.input_ids[0].tolist(), canonical["input_ids"])
        self._image_grid = inputs.image_grid_thw.detach().cpu().tolist()
        self._prefill_token_count = int(inputs.input_ids.shape[1])
        return inputs

    def _install_stage_hooks(self):
        visual = self.model.visual
        merger = visual.merger
        language = self.model.language_model
        self._hooks.extend([
            visual.register_forward_pre_hook(lambda *args: self._open_stage("vision_encode")),
            merger.register_forward_pre_hook(lambda *args: self._switch_stage("vision_encode", "project")),
            merger.register_forward_hook(lambda *args: self._close_stage("project")),
            language.register_forward_pre_hook(lambda *args: self._open_stage(
                "prefill" if not self._prefill_seen else "decode")),
            language.register_forward_hook(self._language_post_hook),
            visual.register_forward_hook(self._visual_post_hook),
        ])
        layers = self.model.language_model.layers
        for index in sorted({0, len(layers) // 2, len(layers) - 1}):
            self._hooks.append(layers[index].self_attn.register_forward_hook(
                self._kv_post_hook(index), with_kwargs=True,
            ))

    def _install_visual_reuse(self):
        """Install the M2 functional replay point before visual compute.

        A forward hook is too late—it would still pay the visual encoder.  Wrapping
        ``visual.forward`` makes the saved wall-clock time real while retaining the
        released project's downstream projection/language path.
        """
        visual = self.model.visual
        self._visual_forward_original = visual.forward

        def forward(*args, **kwargs):
            if self._functional_reuse_active and self._previous_visual is not None:
                rec = get_recorder()
                rec.emit("counter", frame_id=self._active["frame_id"],
                         request_id=self._active["request_id"], scene_id=self._active["scene_id"],
                         payload={"name": "functional_replay", "value": 1,
                                  "kind": "visual_token_reuse", "source": "previous_frame",
                                  "downstream": "project+language_forward"})
                return self._previous_visual
            return self._visual_forward_original(*args, **kwargs)
        visual.forward = forward

    def _language_post_hook(self, *args):
        stage = "prefill" if not self._prefill_seen else "decode"
        self._close_stage(stage)
        self._prefill_seen = True

    def _visual_post_hook(self, module, inputs, output):
        if self._active is not None:
            # Keep the immediately previous visual result even if L2 artifacts are
            # disabled: the M2 intervention needs the tensor, not similarity logging.
            self._visual_tokens = output.detach()

    def _kv_post_hook(self, layer_index):
        def hook(module, args, kwargs, output):
            if self._active is None or not self.enable_l2 or self._prefill_seen:
                return
            cache = kwargs.get("past_key_value")
            if cache is None and len(args) > 3:
                cache = args[3]
            keys = getattr(cache, "key_cache", None)
            if keys is None or len(keys) <= layer_index or keys[layer_index] is None:
                return
            # Capture prefill only; decode appends generated tokens and belongs to a different token set.
            self._kv_tokens[layer_index] = keys[layer_index][..., :self._prefill_token_count, :].detach().clone()
        return hook

    def _open_stage(self, stage):
        if self._active is None:
            return
        rec = get_recorder()
        instance = rec.new_stage_instance_id()
        rec.stage_lifecycle("created", stage, instance, resource_class="gpu", **self._active)
        rec.stage_lifecycle("ready", stage, instance, resource_class="gpu", **self._active)
        rec.stage_lifecycle("started", stage, instance, resource_class="gpu", **self._active)
        context = rec.cuda_span(stage, torch=torch, stream=self.stream, **self._active)
        context.__enter__()
        self._hook_contexts.append((stage, instance, context))

    def _switch_stage(self, previous, current):
        self._close_stage(previous)
        self._open_stage(current)

    def _close_stage(self, stage):
        if not self._hook_contexts:
            return
        actual, instance, context = self._hook_contexts[-1]
        if actual != stage:
            raise RuntimeError("Impromptu stage hook 嵌套错误: expected %s, got %s" % (stage, actual))
        self._hook_contexts.pop()
        context.__exit__(None, None, None)
        get_recorder().stage_lifecycle("completed", stage, instance, resource_class="gpu",
                                       **self._active)

    def _emit_visual_l2(self, frame, inputs):
        rec = get_recorder()
        current = self._visual_tokens
        if current is None:
            rec.emit("tap_summary", frame_id=frame["frame_id"], scene_id=frame["scene_id"],
                     payload={"tap": "visual_output", "coverage": "unavailable",
                              "reason": "visual hook did not fire"})
            return
        provenance = self._visual_provenance(inputs.image_grid_thw, current.shape[0])
        if provenance is None:
            rec.emit("tap_summary", frame_id=frame["frame_id"], scene_id=frame["scene_id"],
                     payload={"tap": "visual_output", "coverage": "partial",
                              "reason": "token count does not match grid provenance"})
            self._previous_visual = None
            return
        ref = rec.write_artifact("visual_token_provenance", provenance,
                                 metadata={"version": "qwen2_5_vl_grid_v1"},
                                 frame_id=frame["frame_id"], scene_id=frame["scene_id"])
        previous = self._previous_visual
        comparable = self._previous_scene == frame["scene_id"] and previous is not None
        if comparable and previous.shape == current.shape:
            cosine = F.cosine_similarity(previous.float(), current.float(), dim=-1)
            vector = cosine.detach().cpu().numpy().astype(np.float16)
            sim_ref = rec.write_artifact(
                "visual_cosine", vector,
                metadata={"tap": "visual_output", "alignment": "same_grid_provenance_v1",
                          "provenance_ref": ref["content_hash"]},
                frame_id=frame["frame_id"], scene_id=frame["scene_id"],
            )
            payload = {"tap": "visual_output", "coverage": "complete",
                       "token_count": int(vector.size), "previous_frame_id": frame["frame_id"] - 1,
                       "provenance_ref": ref["content_hash"], "similarity_ref": sim_ref["content_hash"]}
        else:
            payload = {"tap": "visual_output", "coverage": "complete",
                       "token_count": int(current.shape[0]), "comparison": "no_aligned_previous_frame",
                       "provenance_ref": ref["content_hash"]}
        rec.emit("tap_summary", frame_id=frame["frame_id"], scene_id=frame["scene_id"], payload=payload)
        self._previous_visual = current.detach()
        self._previous_scene = frame["scene_id"]
        self._previous_image_grid = self._image_grid

    def _emit_kv_l2(self, frame, inputs):
        rec = get_recorder()
        token_ids = inputs.input_ids[0].detach().cpu().numpy().astype(np.int32)
        image_id = int(self.model.config.image_token_id)
        visual = self._visual_provenance(inputs.image_grid_thw, int((token_ids == image_id).sum()))
        if visual is None:
            rec.emit("tap_summary", frame_id=frame["frame_id"], scene_id=frame["scene_id"],
                     payload={"tap": "llm_kv", "coverage": "partial",
                              "reason": "image token count does not match grid provenance"})
            self._previous_kv = {}
            return
        provenance = np.full((len(token_ids), 4), -1, dtype=np.int32)
        provenance[:, 0] = 0  # 0=text; second column is its tokenizer id.
        provenance[:, 1] = token_ids
        image_positions = np.flatnonzero(token_ids == image_id)
        provenance[image_positions, 0] = 1  # 1=image; columns 1..3 are (t,row,col).
        provenance[image_positions, 1:] = visual
        prov_ref = rec.write_artifact(
            "llm_kv_token_provenance", provenance,
            metadata={"version": "qwen2_5_vl_kv_image_grid_v1"},
            frame_id=frame["frame_id"], scene_id=frame["scene_id"],
        )
        same_scene = (self._previous_kv_scene == frame["scene_id"]
                      and self._previous_kv_positions is not None
                      and np.array_equal(self._previous_kv_positions, image_positions))
        for index, current in self._kv_tokens.items():
            previous = self._previous_kv.get(index)
            if (same_scene and previous is not None
                    and previous.shape[0] == current.shape[0]
                    and previous.shape[1] == current.shape[1]
                    and previous.shape[3] == current.shape[3]
                    and int(image_positions.max()) < previous.shape[2]):
                # Only visual KV positions align across prompts. Text can change with ego state, so raw
                # sequence indices would be invalid evidence even when their lengths happen to match.
                cur = current[0, :, image_positions, :].transpose(0, 1).reshape(len(image_positions), -1)
                old = previous[0, :, image_positions, :].transpose(0, 1).reshape(len(image_positions), -1)
                cosine = F.cosine_similarity(old.float(), cur.float(), dim=-1)
                vector = cosine.detach().cpu().numpy().astype(np.float16)
                ref = rec.write_artifact(
                    "llm_kv_cosine", vector,
                    metadata={"tap": "llm_kv", "layer": index,
                              "alignment": "image_grid_only_v1",
                              "provenance_ref": prov_ref["content_hash"]},
                    frame_id=frame["frame_id"], scene_id=frame["scene_id"],
                )
                payload = {"tap": "llm_kv", "layer": index, "coverage": "complete",
                           "token_count": int(vector.size), "similarity_ref": ref["content_hash"],
                           "provenance_ref": prov_ref["content_hash"]}
            else:
                payload = {"tap": "llm_kv", "layer": index, "coverage": "complete",
                           "token_count": int(len(image_positions)),
                           "comparison": "no_aligned_previous_frame",
                           "provenance_ref": prov_ref["content_hash"]}
            rec.emit("tap_summary", frame_id=frame["frame_id"], scene_id=frame["scene_id"], payload=payload)
        self._previous_kv = self._kv_tokens
        self._previous_kv_scene = frame["scene_id"]
        self._previous_kv_positions = image_positions

    def _visual_provenance(self, grid_thw, token_count):
        grid = grid_thw.detach().cpu().tolist()
        if len(grid) != 1:
            return None
        t, height, width = (int(value) for value in grid[0])
        merge = int(self.model.config.vision_config.spatial_merge_size)
        if height % merge or width % merge:
            return None
        rows, cols = height // merge, width // merge
        if token_count != t * rows * cols:
            return None
        return np.array([[time, row, col] for time in range(t)
                         for row in range(rows) for col in range(cols)], dtype=np.int32)

    def teardown(self):
        if self.model is not None:
            get_recorder().resolve_cuda_spans(block=True)
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        if self._visual_forward_original is not None:
            self.model.visual.forward = self._visual_forward_original
            self._visual_forward_original = None
        self.model = self.processor = None
        self._prepared.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
