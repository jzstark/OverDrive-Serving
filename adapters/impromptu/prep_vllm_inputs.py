"""预计算 vLLM/SGLang serving adapter 的 canonical 输入（M1b）。

serving 引擎的隔离 env（vLLM 拉 transformers>=4.53.2）与 LlamaFactory 0.9.3（D7 输入合同
所依赖）版本冲突，不能共处一个 env。故在**有 llamafactory 的 impromptu env** 里按 D7 的
`UpstreamInputContract` 预计算每帧的折叠 `input_ids` 与正规化 PNG，写成按 frame_id 可加载的
artifact；serving adapter 只加载喂入，从而保证送进引擎的输入与 HF adapter / golden oracle
逐 bit 一致（D7 严格输入锚）。

    python -m adapters.impromptu.prep_vllm_inputs \
        --stream-dir <stream> --processor-path <base qwen processor> --output <dir>

产出 `<output>/frame_<id>.json`（input_ids + png sha256 + 宽高）与 `<output>/frame_<id>.png`
（正规化图像），另 `manifest.json` 记录 stream_id / contract / 每帧哈希。
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from PIL import Image
from transformers import AutoProcessor

from .golden import CONTRACT_VERSION, UpstreamInputContract, _sha256


def _read_stream(stream_dir):
    """直接读 stream.yaml + manifest.parquet（impromptu env 无 avh core）。"""
    root = Path(stream_dir).expanduser()
    with (root / "stream.yaml").open(encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
    return meta, pq.read_table(root / "manifest.parquet").to_pylist()


def prep(stream_dir, processor_path, output):
    processor = AutoProcessor.from_pretrained(
        Path(processor_path).expanduser(), use_fast=False, local_files_only=True,
    )
    contract = UpstreamInputContract(processor)
    out = Path(output).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    meta, frames = _read_stream(stream_dir)
    rows = []
    for frame in frames:
        extras = json.loads(frame["extras"])
        fid = int(frame["frame_id"])
        with Image.open(frame["sensor_refs"][0]["path"]) as source:
            canonical = contract.canonical(
                extras["prompt"], extras["target_text"], source.convert("RGB"),
            )
        canonical["image"].save(out / ("frame_%d.png" % fid), format="PNG")
        rec = {
            "frame_id": fid,
            "scene_id": frame["scene_id"],
            "source_row_index": extras.get("source_row_index"),
            "sample_id": extras.get("sample_id"),
            "prompt": extras["prompt"],
            "target_text": extras["target_text"],
            "input_ids": canonical["input_ids"],
            "image_png_sha256": canonical["image_png_sha256"],
            "image_width": canonical["image_width"],
            "image_height": canonical["image_height"],
        }
        (out / ("frame_%d.json" % fid)).write_text(
            json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        rows.append({k: rec[k] for k in ("frame_id", "scene_id", "source_row_index",
                                         "image_png_sha256", "image_width", "image_height")})
        rows[-1]["input_ids_sha256"] = _sha256(json.dumps(rec["input_ids"]).encode())
        rows[-1]["input_ids_length"] = len(rec["input_ids"])

    manifest = {
        "contract": CONTRACT_VERSION,
        "stream_id": meta.get("stream_id"),
        "stream_hash": meta.get("stream_hash"),
        "processor_path": str(Path(processor_path).expanduser()),
        "n_frames": len(rows),
        "frames": rows,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-dir", required=True)
    ap.add_argument("--processor-path", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    m = prep(args.stream_dir, args.processor_path, args.output)
    print(json.dumps({"stream_id": m["stream_id"], "n_frames": m["n_frames"],
                      "output": args.output}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
