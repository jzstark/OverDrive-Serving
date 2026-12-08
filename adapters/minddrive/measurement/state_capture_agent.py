"""Bounded real simulator ticks for model replay, with no route score claim."""
import os
from pathlib import Path

import torch
from adapters.minddrive.measurement.precision_screen_agent import PrecisionScreenAgent
from minddrive_state_capture import Recorder, calibration
from experiment_utils import save


def get_entry_point():
    return 'StateCaptureAgent'


class StateCaptureAgent(PrecisionScreenAgent):
    def setup(self, path_to_conf_file):
        self._capture_count=int(os.environ.get('OD_STATE_CAPTURE_COUNT','20'))
        if self._capture_count not in (20,200):
            raise ValueError('only registered 20/200-tick captures are allowed')
        if self._capture_count==200:
            from adapters.minddrive.measurement.capture_limits import check
            check('/out',before_start=True)
        # The parent reseeds before constructing the real model.
        save('/out/state_calibration.json', calibration('/out/synthetic_capture'))
        if os.environ.get('OD_RAW_CAPTURE') == '1':
            from minddrive_service_capture import calibration as raw_calibration
            save('/out/raw_calibration.json', raw_calibration('/out/synthetic_raw_capture'))
        super().setup(path_to_conf_file)
        assert os.environ['OD_PRECISION'] == 'native'
        self._state_recorder = Recorder(self.model, '/out/model_capture')
        if os.environ.get('OD_RAW_CAPTURE') == '1':
            from minddrive_service_capture import install
            install(self, '/out/raw_capture')

    def run_step(self, input_data, timestamp):
        if self._capture_count==200:
            from adapters.minddrive.measurement.capture_limits import check
            check('/out')
        result = super().run_step(input_data, timestamp)
        if self._capture_count==200:
            check('/out')
        count = len(self._state_recorder.rows)
        assert count == self.step + 1
        print('STATE_CAPTURE_TICK', count, float(timestamp), flush=True)
        if count == self._capture_count:
            torch.cuda.synchronize()
            save('/out/capture_complete.json', dict(frames=count, score_claim=False,
                 simulation_time_s=float(timestamp), purpose='captured-input replay verification'))
            self._screen_rows.flush()
            os._exit(0)
        return result
