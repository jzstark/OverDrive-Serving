"""Input-fidelity contract shared by Impromptu's HF adapter and golden oracle.

The released SGLang entry point builds prompt ids through LlamaFactory's
``qwen2_vl`` PPO path and sends a separately regularized PNG to the engine.
This module preserves those two inputs as the canonical comparison surface.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml


IMAGE_MAX_PIXELS = 262144
IMAGE_MIN_PIXELS = 1024
CONTRACT_VERSION = "impromptu_sglang_input_v1"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def collapse_image_tokens(token_ids, image_token_id):
    """Match SGLang's one-placeholder representation to HF's expanded ids."""
    collapsed = []
    previous_was_image = False
    for token_id in token_ids:
        is_image = int(token_id) == int(image_token_id)
        if not is_image or not previous_was_image:
            collapsed.append(int(token_id))
        previous_was_image = is_image
    return collapsed


class UpstreamInputContract:
    """Use the same LlamaFactory template and image normalization as SGLang."""

    def __init__(self, processor):
        from llamafactory.data import get_template_and_fix_tokenizer
        from llamafactory.hparams import DataArguments

        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.template = get_template_and_fix_tokenizer(
            self.tokenizer, DataArguments(template="qwen2_vl", cutoff_len=4096),
        )
        self.template.mm_plugin.expand_mm_tokens = False

    def regularize_image(self, image):
        return self.template.mm_plugin._regularize_images(
            [image], image_max_pixels=IMAGE_MAX_PIXELS,
            image_min_pixels=IMAGE_MIN_PIXELS,
        )["images"][0]

    def prompt_ids(self, prompt, target_text, image):
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": target_text},
        ]
        messages = self.template.mm_plugin.process_messages(
            messages, [image], [], [], self.processor,
        )
        input_ids, _ = self.template.encode_oneturn(self.tokenizer, messages)
        input_ids, _ = self.template.mm_plugin.process_token_ids(
            input_ids, None, [image], [], [], self.tokenizer, self.processor,
        )
        return list(map(int, input_ids))

    def canonical(self, prompt, target_text, image):
        image = self.regularize_image(image)
        png = io.BytesIO()
        image.save(png, format="PNG")
        return {
            "input_ids": self.prompt_ids(prompt, target_text, image),
            "image": image,
            "image_png_sha256": _sha256(png.getvalue()),
            "image_width": image.width,
            "image_height": image.height,
        }

    def validate_hf_ids(self, hf_input_ids, canonical_ids):
        actual = collapse_image_tokens(hf_input_ids, self.processor.image_token_id)
        if actual != canonical_ids:
            raise ValueError(
                "HF prompt ids differ from the upstream LlamaFactory qwen2_vl PPO contract"
            )


def _load_frames(stream_dir):
    root = Path(stream_dir)
    with (root / "stream.yaml").open(encoding="utf-8") as fh:
        metadata = yaml.safe_load(fh)
    if metadata.get("stream_id") != "impromptu/mini":
        raise ValueError("golden input subset must be the pre-registered impromptu/mini stream")
    return pq.read_table(root / "manifest.parquet").to_pylist()


def input_check(stream_dir, processor_path):
    """Check all 138 locally available unique observations before oracle installation."""
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        Path(processor_path), use_fast=False, local_files_only=True,
    )
    contract = UpstreamInputContract(processor)
    mismatches, rows = [], []
    for frame in _load_frames(stream_dir):
        extras = json.loads(frame["extras"])
        with Image.open(frame["sensor_refs"][0]["path"]) as source:
            canonical = contract.canonical(
                extras["prompt"], extras["target_text"], source.convert("RGB"),
            )
        # HF's default chat template moves the image token to the start of the
        # user message. The released LlamaFactory template preserves its place
        # inside the source prompt, so feed its canonical serialization instead.
        chat = processor.tokenizer.decode(canonical["input_ids"], skip_special_tokens=False)
        hf = processor(text=[chat], images=[canonical["image"]], padding=True,
                       return_tensors="pt")
        normalized_hf_ids = collapse_image_tokens(
            hf.input_ids[0].tolist(), processor.image_token_id,
        )
        equal = normalized_hf_ids == canonical["input_ids"]
        if not equal:
            mismatches.append(int(frame["frame_id"]))
        rows.append({
            "frame_id": int(frame["frame_id"]),
            "source_row_index": extras["source_row_index"],
            "input_ids_sha256": _sha256(json.dumps(canonical["input_ids"]).encode()),
            "input_ids_length": len(canonical["input_ids"]),
            "image_png_sha256": canonical["image_png_sha256"],
            "image_width": canonical["image_width"],
            "image_height": canonical["image_height"],
            "image_grid_thw": hf.image_grid_thw.tolist(),
            "hf_prompt_ids_match": equal,
        })
    return {
        "contract": CONTRACT_VERSION,
        "n_frames": len(rows),
        "mismatched_frame_ids": mismatches,
        "rows": rows,
        "valid": not mismatches,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream-dir", required=True)
    parser.add_argument("--processor-path", required=True)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = input_check(args.stream_dir, args.processor_path)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
