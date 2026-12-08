"""NVIDIA Alpamayo (FlashDrive implementation) as an OverDrive program.

Inputs are the recorded four-camera windows of one development clip
(`raw.pt`, 10 Hz); the stream takes every second window (5 Hz). The trajectory
is the generated reasoning text plus the six-second waypoints of the action head.
"""
import json
from pathlib import Path

from overdrive import Program, Request

HERE = Path(__file__).resolve().parent
WEIGHTS = str(Path(__file__).resolve().parents[3] / 'runs/streaming/flashdrive_weights_20261027' /
           'models--z-lab--Alpamayo-1.5-10B/snapshots/03637f1f3acac01d8bf5a094147d6352570e6c46')
GATE_M = 0.05     # execution gate: identical text, max XY point distance <= 5 cm


class Alpamayo(Program):
    spec = 'spec.json'
    model = dict(model=WEIGHTS)
    _raw = None
    _raw_path = None

    def _load(self, inputs):
        path = Path(inputs) / 'raw.pt'
        if self._raw_path != path:
            import torch
            self._raw = torch.load(path, weights_only=True, map_location='cpu')
            self._raw_path = path
        return self._raw

    def frame_ids(self, inputs):
        for name in ('raw_identity.json', 'complete.json'):
            manifest = Path(inputs) / name
            if manifest.is_file():
                windows = json.loads(manifest.read_text()).get('windows')
                if isinstance(windows, int):
                    return list(range(0, windows, 2))
        return list(range(0, len(self._load(inputs)['windows']), 2))

    def frame(self, inputs, frame_id):
        import torch
        raw = self._load(inputs)
        w = raw['windows'][frame_id]
        frames = torch.stack([torch.stack([raw['frames'][k] for k in group]) for group in w['frame_keys']])
        return dict(index=frame_id, frames=frames, camera_indices=w['camera_indices'],
                    **{k: w[k] for k in ('ego_history_xyz', 'ego_history_rot', 'ego_future_xyz', 'ego_future_rot')})

    def request(self, frame):
        return Request(tokens=[], payload=frame, frame_id=frame['index'])

    def warmup(self, frames):
        """The first three windows build the history; they are not measured."""
        frames = list(frames)
        return frames[:3], frames[3:]

    def trajectory(self, out):
        return dict(text=out.text, xy=[p[:2] for p in _points(out.data.get('xyz'))])

    def deviates(self, trajectory, reference):
        if trajectory['text'] != reference['text'] or len(trajectory['xy']) != len(reference['xy']):
            return True
        return max(((a - c) ** 2 + (b - d) ** 2) ** .5
                   for (a, b), (c, d) in zip(trajectory['xy'], reference['xy'])) > GATE_M


def _points(xyz):
    """Flatten FlashDrive's nested [batch, sets, samples, T, 3] list to T points."""
    while xyz and isinstance(xyz[0], list) and xyz[0] and isinstance(xyz[0][0], list):
        xyz = xyz[0]
    return xyz or []
