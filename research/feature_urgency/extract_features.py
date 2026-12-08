"""Frozen SimLingo native forward, first-prefill residual taps, local assets only."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
UPSTREAM = Path("/home/stark/Code/overdrive_upstream/simlingo")
BASE = Path("/home/stark/.cache/huggingface/hub/models--OpenGVLab--InternVL2-1B/snapshots/0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187")
CHECKPOINT = Path("/home/stark/overdrive_data/checkpoints/simlingo/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt")
CONFIG = CHECKPOINT.parents[2] / ".hydra" / "config.yaml"
os.environ["HF_MODULES_CACHE"] = str(ROOT / "artifacts" / "hf_modules")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = str(ROOT / "artifacts" / "matplotlib")
sys.path.insert(0, str(UPSTREAM))

import cv2
import hydra
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
from transformers import AutoProcessor
from simlingo_training.dataloader.datamodule import DataModule
from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess
from team_code.simlingo_utils import get_camera_intrinsics, get_camera_extrinsics


def load_model():
    cfg = OmegaConf.load(CONFIG)
    cfg.model.vision_model.variant = str(BASE)
    cfg.model.language_model.variant = str(BASE)
    processor = AutoProcessor.from_pretrained(str(BASE), trust_remote_code=True, local_files_only=True)
    DataModule(base_dataset=cfg.data_module.base_dataset, processor=processor,
               encoder_variant=str(BASE), llm_variant=str(BASE), use_global_img=False)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = hydra.utils.instantiate(cfg.model, cfg_data_module=cfg.data_module,
                                       processor=processor, cache_dir=str(ROOT / "artifacts" / "model_cache"),
                                       _recursive_=False).to("cuda")
    finally:
        torch.set_default_dtype(dtype)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval().requires_grad_(False)
    return model, processor


def driving_input(row, directory, tokenizer):
    # Mirror agent.tick: JPEG round-trip, bottom crop, native two-tile transform.
    camera = cv2.imread(str(directory / row["image"]))
    _, jpeg = cv2.imencode(".jpg", camera)
    camera = cv2.imdecode(jpeg, cv2.IMREAD_UNCHANGED)
    rgb = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
    rgb = rgb[:int(rgb.shape[0] - (rgb.shape[0] * 4.8) // 16), :, :]
    tiles = dynamic_preprocess(Image.fromarray(rgb), image_size=448, use_thumbnail=False, max_num=2)
    pixels = torch.stack([build_transform(input_size=448)(tile) for tile in tiles])
    if len(tiles) != 2:
        raise ValueError("native agent hard-codes two image tiles")
    speed = round(row["speed_mps"], 1)
    prompt = "Current speed: %s m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. What should the ego do next?" % speed
    spec = importlib.util.spec_from_file_location("pilot_conversation", BASE / "conversation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    template = module.get_conv_template("internlm2-chat")
    template.append_message(template.roles[0], "<image>\n" + prompt)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    system_prompt = template.system_template.replace("{system_message}", template.system_message) + template.sep
    query = query.replace(system_prompt, "")
    query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * 512 + "</img>", 1)
    tokens = tokenizer([query], padding=True, return_tensors="pt", add_special_tokens=False)
    ids = tokens["input_ids"].cuda()
    valid = ids != tokenizer.pad_token_id
    label = LanguageLabel(phrase_ids=ids, phrase_valid=valid, phrase_mask=valid,
                          placeholder_values=[{tokenizer.convert_tokens_to_ids("<TARGET_POINT>"):
                                               np.asarray(row["target_points"], dtype=np.float32)}],
                          language_string=[query], loss_masking=None)
    return DrivingInput(camera_images=pixels.view(1, 1, 2, 3, 448, 448).cuda().bfloat16(),
                        image_sizes=None, camera_intrinsics=(get_camera_intrinsics(448, 448, 110).unsqueeze(0).cuda(),),
                        camera_extrinsics=(get_camera_extrinsics().unsqueeze(0).cuda(),),
                        vehicle_speed=torch.tensor([[speed]], device="cuda", dtype=torch.float32),
                        target_point=torch.tensor([row["target_points"][0]], device="cuda"),
                        prompt=label, prompt_inference=label)


class FeatureTaps:
    def __init__(self, model):
        self.model = model
        self.language = model.language_model.model
        self.layer_name, self.layers = next((name, module) for name, module in self.language.named_modules()
                                           if name.endswith("layers") and isinstance(module, torch.nn.ModuleList))
        self.indices = {"M": (len(self.layers) - 1) // 2, "L": len(self.layers) - 1}
        self.vision = model.vision_model.image_encoder.model
        self.original = self.vision.extract_feature
        self.handles = []
        self.reset()

    def reset(self):
        self.values, self.meta = {}, {}
        self.calls = 0
        self.position = None
        self.start = time.perf_counter()

    def save(self, name, vector, shape):
        self.values[name] = vector.detach().float().cpu().numpy().copy()
        self.meta[name] = {"tensor_shape": list(shape), "ready_after_start_s": time.perf_counter() - self.start}

    def before_language(self, module, args, kwargs):
        self.calls += 1
        if self.calls == 1:
            mask = kwargs["attention_mask"]
            self.position = int(torch.where(mask[0].bool())[0][-1])
            self.meta["prefill"] = {"length": int(mask.shape[-1]), "last_valid_position": self.position,
                                     "valid_tokens": int(mask.sum()), "call_index": 0}

    def block_hook(self, name):
        def hook(module, args, output):
            if self.calls == 1:
                hidden = output[0] if isinstance(output, tuple) else output
                self.save(name, hidden[0, self.position], hidden.shape)
        return hook

    def install(self):
        def extract(pixels):
            output = self.original(pixels)
            self.save("V", output.reshape(-1, output.shape[-1]).mean(0), output.shape)
            return output
        self.vision.extract_feature = extract
        self.handles.append(self.language.register_forward_pre_hook(self.before_language, with_kwargs=True))
        for name, index in self.indices.items():
            self.handles.append(self.layers[index].register_forward_hook(self.block_hook(name)))

    def remove(self):
        self.vision.extract_feature = self.original
        for handle in self.handles:
            handle.remove()
        self.handles = []


def prediction_equal(a, b):
    return all(torch.equal(x, y) if torch.is_tensor(x) else x == y for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    output_dir = ROOT / "artifacts" / "features"
    output_dir.mkdir(parents=True, exist_ok=True)
    split_path = ROOT / "artifacts" / "review" / "split.pilot.json"
    split = json.loads(split_path.read_text())  # Must be frozen before model extraction.
    model, processor = load_model()
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    taps = FeatureTaps(model)
    records, arrays = [], {name: [] for name in ("V", "M", "L")}
    episodes = sorted((ROOT / "artifacts" / "pilot").glob("*/frames.json"))
    if not episodes:
        raise ValueError("no captured episodes")
    with torch.inference_mode():
        for frames_path in episodes:
            for row in json.loads(frames_path.read_text()):
                if row["group_id"] not in split:
                    raise ValueError("capture group absent from frozen split")
                native = driving_input(row, frames_path.parent, tokenizer)
                ids = native.prompt_inference.phrase_ids[0]
                image_positions = torch.where(ids == tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>"))[0]
                last_valid = int(torch.where(native.prompt_inference.phrase_valid[0])[0][-1])
                if len(image_positions) != 512 or int(image_positions[-1]) >= last_valid:
                    raise RuntimeError("visual prefix not visible to chosen readout token")
                if not records:
                    model(native)  # warmup, excluded from smoke timing
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    baseline = model(native)
                    torch.cuda.synchronize()
                    baseline_time = time.perf_counter() - start
                    taps.install()
                taps.reset()
                prediction = model(native)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - taps.start
                if set(taps.values) != {"V", "M", "L"}:
                    raise RuntimeError("missing native feature taps")
                if taps.position != last_valid or taps.meta["prefill"]["length"] != len(ids):
                    raise RuntimeError("hook does not refer to original input prefill")
                taps.meta["prefill"]["image_token_span"] = [int(image_positions[0]), int(image_positions[-1])]
                taps.meta["prefill"]["image_tokens"] = len(image_positions)
                if not records:
                    smoke = {"outputs_bitwise_equal": prediction_equal(baseline, prediction),
                             "baseline_forward_s": baseline_time, "hooked_forward_s": elapsed,
                             "timing_status": "one warm smoke pair; not an overhead estimate",
                             "layers": taps.indices, "layer_path": taps.layer_name,
                             "meta": taps.meta, "vector_shapes": {k: list(v.shape) for k, v in taps.values.items()}}
                    (output_dir / "hook_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
                    if not smoke["outputs_bitwise_equal"]:
                        raise RuntimeError("feature hooks changed native prediction")
                    print(json.dumps(smoke), flush=True)
                for name in arrays:
                    arrays[name].append(taps.values[name])
                # Annotation fields cannot reach driving_input/model.
                records.append({key: row[key] for key in ("episode_id", "group_id", "frame_id", "time_s", "carla_time_s")})
                records[-1]["image_sha256"] = hashlib.sha256((frames_path.parent / row["image"]).read_bytes()).hexdigest()
                records[-1]["observable_fields_sha256"] = hashlib.sha256(json.dumps(
                    {key: row[key] for key in ("speed_mps", "target_points")}, sort_keys=True).encode()).hexdigest()
                records[-1].update({"feature_meta": taps.meta, "forward_s": elapsed})
                if len(records) % 20 == 0:
                    print("cached %d frames" % len(records), flush=True)
                if args.limit and len(records) >= args.limit:
                    break
            if args.limit and len(records) >= args.limit:
                break
        taps.remove()
    np.savez_compressed(output_dir / "vectors.npz", **{name: np.stack(values) for name, values in arrays.items()})
    (output_dir / "index.json").write_text(json.dumps(records, indent=2) + "\n")
    sha = hashlib.sha256()
    with CHECKPOINT.open("rb") as checkpoint:
        for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
            sha.update(block)
    provenance = {"checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha.hexdigest(),
                  "base_snapshot": BASE.name, "torch": torch.__version__, "frozen_parameters": True,
                  "frames": len(records), "tap_indices": taps.indices, "layer_path": taps.layer_name,
                  "extract_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
                  "driving_source_sha256": hashlib.sha256((UPSTREAM / "simlingo_training/models/driving.py").read_bytes()).hexdigest(),
                  "input_protocol": "native tick image/prompt protocol; simulator truth speed/navigation, no UKF/GNSS",
                  "cache_protocol": "V mean projected tokens; M/L last valid input residual, first language forward",
                  "prefill_causal_visibility": "batch=1 unpadded input; image tokens precede last valid token",
                  "online_timing": "ready_after_start_s includes CPU cache copy; capture occurred in an earlier offline run"}
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
