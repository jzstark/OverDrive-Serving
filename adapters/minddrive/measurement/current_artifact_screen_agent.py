"""Bind the current finite-search artifact to the existing development route."""
import importlib.util
import json
import os
from pathlib import Path
import shutil

import cv2
import torch
from adapters.minddrive.measurement.precision_screen_agent import PrecisionScreenAgent
from minddrive_artifact_worker import inventory


def get_entry_point():
    return 'CurrentArtifactScreenAgent'


def selections(path):
    ignored = {'time_taken_ms', 'configs_hash', 'found_by_coordesc'}
    return {str(p.relative_to(path)): {k: v for k, v in json.loads(p.read_text()).items() if k not in ignored}
            for p in path.rglob('*.best_config')}


class CurrentArtifactScreenAgent(PrecisionScreenAgent):
    def setup(self, config):
        self._current_candidate = os.environ['OD_CURRENT_CANDIDATE'] == '1'
        self._current_context = json.loads(Path('/requests.json').read_text())['context']
        c = self._current_context
        assert torch.__version__ == c['torch']
        torch.set_num_threads(c['threads'])
        torch.set_num_interop_threads(c['interop_threads'])
        torch.backends.cudnn.benchmark = c['cudnn_benchmark']
        torch.backends.cudnn.deterministic = c['cudnn_deterministic']
        torch.use_deterministic_algorithms(c['deterministic_algorithms'])
        initial = torch.load('/inputs/initial.pt', map_location='cpu', weights_only=False)
        cv2.setNumThreads(initial['opencv_threads'])
        seed = Path('/artifact_seed')
        if self._current_candidate:
            manifest = json.loads((seed/'manifest.json').read_text())
            for name, env in [('inductor', 'TORCHINDUCTOR_CACHE_DIR'), ('triton', 'TRITON_CACHE_DIR')]:
                assert inventory(seed/name) == manifest[name]
                target = Path(os.environ[env])
                assert not target.exists()
                shutil.copytree(seed/name, target)
            self._current_selections = selections(seed/'inductor')
            assert len(self._current_selections) == 24
        super().setup(config)
        self.model.save_path = '/out/model_text/'
        if self._current_candidate:
            spec = importlib.util.spec_from_file_location('candidate', '/work/program.py')
            program = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(program)
            assert program.OPTIONS == dict(token=1, camera=6, half=1, compile=1)
            program.setup(dict(agent=self, model=self.model, pipeline=self.inference_only_pipeline))
        identity = json.loads(Path('/out/model_identity.json').read_text())
        identity.update(mode='current_artifact' if self._current_candidate else 'native',
            parameter_dtypes={n: sorted({str(p.dtype) for p in m.parameters()}) for n, m in self.model.named_children()},
            threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
            opencv_threads=cv2.getNumThreads(), restored_artifact=self._current_candidate,
            artifact_identity=json.loads(Path('/delivery_identity.json').read_text()))
        Path('/out/model_identity.json').write_text(json.dumps(identity, indent=2))

    def check_current_cache(self, label):
        if not self._current_candidate:
            return
        actual = selections(Path(os.environ['TORCHINDUCTOR_CACHE_DIR']))
        result = dict(equal=actual == self._current_selections, entries=len(actual), selected=actual)
        Path('/out/cache_'+label+'.json').write_text(json.dumps(result, indent=2))
        assert result['equal'], 'current artifact tuning choices changed'

    def run_step(self, data, timestamp):
        c = self._current_context
        with torch.inference_mode(c['inference_mode']), torch.set_grad_enabled(c['grad_enabled']):
            result = super().run_step(data, timestamp)
        if self.step < 20 or self.step % 100 == 0:
            self.check_current_cache('tick_%04d'%self.step)
        return result

    def destroy(self):
        try:
            self.check_current_cache('final')
            for transform in self.inference_only_pipeline.transforms:
                if hasattr(transform, 'pool'):
                    transform.pool.shutdown(wait=True)
        finally:
            super().destroy()
