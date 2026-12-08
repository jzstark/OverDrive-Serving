"""Development precision pair; actual official evaluator supplies route outcomes."""
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from team_code.minddrive_b2d_agent import MinddriveAgent


def get_entry_point():
    return 'PrecisionScreenAgent'


def fp32_tree(value):
    if torch.is_tensor(value):
        return value.float()
    if isinstance(value, tuple):
        return tuple(fp32_tree(x) for x in value)
    if isinstance(value, list):
        return [fp32_tree(x) for x in value]
    if isinstance(value, dict):
        return {k: fp32_tree(v) for k, v in value.items()}
    return value


class PrecisionScreenAgent(MinddriveAgent):
    def setup(self, path_to_conf_file):
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        super().setup(path_to_conf_file)
        mode = os.environ['OD_PRECISION']
        assert mode in ('native', 'fp16_vision')
        if mode == 'fp16_vision':
            backbone = copy.deepcopy(self.model.img_backbone).half()
            original_forward = backbone.forward

            def half_forward(x):
                with torch.autocast('cuda', dtype=torch.float16):
                    value = original_forward(x.half())
                return fp32_tree(value)

            backbone.forward = half_forward
            self.model.img_backbone = backbone
        self._screen_last_time = None
        self._screen_rows = open('/out/ticks.jsonl', 'x', buffering=1)
        identity = dict(mode=mode, torch=torch.__version__, seed=0,
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32,
                        parameter_dtypes={name: sorted({str(p.dtype) for p in module.parameters()})
                                          for name, module in self.model.named_children()},
                        model_training=self.model.training,
                        timestamp='simulator GameTime supplied to run_step',
                        qualification='development_only')
        Path('/out/model_identity.json').write_text(json.dumps(identity, indent=2))

    def run_step(self, input_data, timestamp):
        from adapters.minddrive.measurement.precision_screen_record import make_record
        before = time.monotonic_ns()
        control = super().run_step(input_data, timestamp)
        after = time.monotonic_ns()
        row = make_record(self.step, timestamp, self._screen_last_time, before, after,
                          [control.steer, control.throttle, control.brake],
                          self.pid_metadata['plan'], self.metric_info[self.step],
                          {name: value[0] for name, value in input_data.items()})
        self._screen_rows.write(json.dumps(row, allow_nan=False) + '\n')
        self._screen_last_time = float(timestamp)
        return control

    def destroy(self):
        if hasattr(self, '_screen_rows'):
            self._screen_rows.close()
        super().destroy()
