"""One raw driving image to one parsed trajectory, synchronous in both engines."""
import argparse
import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time

from PIL import Image
from analyze_decode_tools import error, trajectory
from overdrive.program import Output, load_program

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / 'runs/streaming/interaction_20261103'
INPUTS = CAMPAIGN / 'impromptu_new_inputs'
ENTRY = ROOT / 'overdrive/examples/impromptu/impromptu.py'


def read(path):
    return json.loads(path.read_text())


def dataset():
    image_root = Path(os.environ['NUSCENES_ROOT'])
    records = read(ROOT / 'evidence/impromptu_manifest.json')
    warm = read(ROOT / 'evidence/impromptu_warmup.json')
    assert len(records) == len({r['source_image_sha256'] for r in records}) == 171
    for row in [*records, warm]:
        row['source_image'] = str(image_root / row['source_image'])
        if 'source_image_sha256' in row and hashlib.sha256(Path(row['source_image']).read_bytes()).hexdigest() != row['source_image_sha256']:
            raise ValueError(f"source mismatch for {row['sample_id']}")
    refs = {r['frame_id']: trajectory(r['text']) for r in
            read(CAMPAIGN / 'impromptu_expanded/hf/records.json') if r['repeat'] == 0}
    assert set(refs) == {r['frame_id'] for r in records} and all(len(v) == 6 for v in refs.values())
    assert warm['image_png_sha256'] not in {r['image_png_sha256'] for r in records}
    return records, refs, warm


@contextmanager
def canonicalizer(log):
    proc = subprocess.Popen([os.environ['OVERDRIVE_PREP_PYTHON'],
                             str(ROOT/'scripts/streaming/baseline_impromptu_prepare.py')],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT)),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
    try:
        assert json.loads(proc.stdout.readline())['ready']

        def prepare(row):
            proc.stdin.write(json.dumps(row) + '\n')
            proc.stdin.flush()
            item = json.loads(proc.stdout.readline())
            if item['input_ids'] != row['input_ids'] or item['image_png_sha256'] != row['image_png_sha256']:
                raise ValueError('raw input diverged from frozen image or prompt')
            image = Image.open(io.BytesIO(base64.b64decode(item['image']))).convert('RGB')
            return dict(id=row['frame_id'], ids=item['input_ids'], image=image)
        yield prepare
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)


def start_engine(arm, program):
    if arm == 'overdrive':
        from overdrive.backends.vllm import VLLM
        backend = VLLM()
        theta = dict(precision='fp8', template=1, spec=4, window='2_4')
        backend.start(program, theta)
        return (lambda frame: backend.run(program.request(frame))), dict(
            config=theta, build=backend.build(), installed=backend.installed())
    import tensorrt_llm
    from tensorrt_llm import LLM, SamplingParams
    from transformers import AutoTokenizer
    model = program.model['model']
    engine = LLM(model=model)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    sampling = SamplingParams(temperature=0, max_tokens=256)

    def invoke(frame):
        text = tokenizer.decode(frame['ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if tokenizer.encode(text, add_special_tokens=False) != frame['ids']:
            raise ValueError('serialized TensorRT prompt changed input IDs')
        prompt = dict(prompt=text, multi_modal_data={'image': [frame['image']]})
        value = engine.generate([prompt], sampling_params=sampling)[0].outputs[0]
        return Output(tokens=list(value.token_ids), text=value.text)
    return invoke, dict(version=tensorrt_llm.__version__, model=model, max_tokens=256, temperature=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=['overdrive', 'trt'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    records, refs, warm = dataset()
    program = load_program(ENTRY)
    with (args.out/'prepare.log').open('w') as log, canonicalizer(log) as prepare:
        invoke, identity = start_engine(args.arm, program)
        (args.out/'identity.json').write_text(json.dumps(identity, indent=2))
        warm_output = invoke(prepare(warm))
        if program.trajectory(warm_output) is None:
            raise ValueError(f'invalid warmup trajectory: {warm_output.text!r}')
        print('warmup passed', flush=True)
        with (args.out/'rows.jsonl').open('x') as out:
            for index, row in enumerate(records):
                start = time.perf_counter_ns()
                frame = prepare(row)
                ready = time.perf_counter_ns()
                value = invoke(frame)
                path = program.trajectory(value)
                end = time.perf_counter_ns()
                distance = error(path or [], refs[row['frame_id']])
                result = dict(frame_id=row['frame_id'], scene_id=row['scene_id'], sample_id=row['sample_id'],
                              wall_ms=(end-start)/1e6, prepare_ms=(ready-start)/1e6,
                              trajectory=path, mean_error_hf_m=distance, deviation=distance is None or distance > 0.5,
                              mean_error_label_m=error(path or [], trajectory(row['target_text'])),
                              tokens=value.tokens, text=value.text)
                out.write(json.dumps(result) + '\n')
                out.flush()
                if (index+1) % 20 == 0:
                    print(f'{index+1}/{len(records)}', flush=True)
    (args.out/'complete.json').write_text(json.dumps(dict(count=len(records))))
    print('complete', flush=True)


if __name__ == '__main__':
    main()
