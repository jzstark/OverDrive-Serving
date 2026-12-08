"""Impromptu-VLA as an OverDrive program: the entry code its released deployment already has.

Inputs are the canonical per-frame records (folded input_ids and a normalized
PNG) produced by adapters/impromptu/prep_vllm_inputs.py.
"""
import json
import math
import os
import re
from pathlib import Path

from overdrive import Program, Request

HERE = Path(__file__).resolve().parent
WEIGHTS = os.environ.get('OVERDRIVE_IMPROMPTU_MODEL', '/home/stark/overdrive_data/golden/impromptu_mini_v1/model_view')
POINT = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


class Impromptu(Program):
    spec = 'spec.json'
    model = dict(model=WEIGHTS, trust_remote_code=True, dtype='bfloat16', gpu_memory_utilization=0.8,
                 max_model_len=4096, max_num_seqs=1, enforce_eager=False, enable_prefix_caching=True,
                 limit_mm_per_prompt={'image': 1})

    def frame_ids(self, inputs):
        return [f['frame_id'] for f in json.loads((Path(inputs) / 'manifest.json').read_text())['frames']]

    def frame(self, inputs, frame_id):
        from PIL import Image
        record = json.loads((Path(inputs) / f'frame_{frame_id}.json').read_text())
        image = Image.open(Path(inputs) / f'frame_{frame_id}.png').convert('RGB')
        return dict(id=frame_id, ids=record['input_ids'], image=image)

    def request(self, frame):
        return Request(tokens=frame['ids'], image=frame['image'], max_tokens=256, frame_id=frame['id'])

    def trajectory(self, out):
        """Six [x, y] points after the planning header; None if they cannot be parsed."""
        points = [(float(x), float(y)) for x, y in POINT.findall(out.text)]
        return points[-6:] if len(points) >= 6 else None

    def deviates(self, trajectory, reference):
        """An input deviates if its points are missing or move by more than 0.5 m on average."""
        if trajectory is None or reference is None:
            return trajectory != reference
        return sum(math.dist(p, q) for p, q in zip(trajectory, reference)) / len(reference) > 0.5

    def value(self, name):
        if name == 'format_tokens':
            return json.loads((HERE / 'format_tokens.json').read_text())['tokens']
        raise KeyError(name)
