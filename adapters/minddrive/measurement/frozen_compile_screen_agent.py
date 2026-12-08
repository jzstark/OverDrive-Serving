"""Closed-loop candidate bound to the saved deployment-service cache A."""
import copy
import json
import os
from pathlib import Path
import shutil
from concurrent.futures import ThreadPoolExecutor

import torch
from adapters.minddrive.measurement.precision_screen_agent import PrecisionScreenAgent, fp32_tree
from adapters.minddrive.execution import freeze_token_registration
from adapters.minddrive.image_execution import ImagePreparationRewrite
from adapters.minddrive.replay_l2 import _move_batch_to_cuda
from experiment_utils import clone, compare, outputs, restore, save, sha256
from minddrive_deployment_baseline import full_state
from minddrive_state_capture import execution_context, restore_rng, weights_digest
from analyze_minddrive_service_pair import config_comparison


def get_entry_point():
    return 'FrozenCompileScreenAgent'


def selected(cache):
    return {str(p.relative_to(cache)):json.loads(p.read_text()) for p in cache.rglob('*.best_config')}


class FrozenCompileScreenAgent(PrecisionScreenAgent):
    def setup(self, path_to_conf_file):
        seed, capture = Path('/compile_seed'), Path('/identity_capture/model_capture')
        cache = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
        assert sha256(seed/'cache_files.json') == '8ddda36d086ba1efec80592979a5ddc38f17e5149b8fca5ee2d325f38fea5a2d'
        index = json.loads((seed/'cache_files.json').read_text())
        assert all(sha256(seed/'inductor_cache'/r['path']) == r['sha256'] for r in index)
        assert not cache.exists()
        shutil.copytree(seed/'inductor_cache', cache)
        self._cache = cache
        self._cache_reference = selected(seed/'inductor_cache')
        super().setup(path_to_conf_file)  # Native precision setup; install the full candidate below.
        assert weights_digest(self.model) == json.loads((capture/'weights.json').read_text())
        transforms = self.inference_only_pipeline.transforms
        self._registration = freeze_token_registration(transforms)
        image_index = next(i for i,t in enumerate(transforms) if type(t).__name__ == 'ResizeCropFlipRotImage')
        original = transforms[image_index]
        assert not original.training and original.data_aug_conf['rot_lim'] == (0., 0.)
        parallel = object.__new__(ImagePreparationRewrite)
        parallel.original = original
        parallel.pool = ThreadPoolExecutor(max_workers=6)
        transforms[image_index] = parallel
        self._camera_pool = parallel.pool
        backbone = copy.deepcopy(self.model.img_backbone).half()
        forward = torch.compile(backbone.forward, mode='reduce-overhead')
        def compiled(x):
            with torch.autocast('cuda', dtype=torch.float16):
                value = forward(x.half())
            return fp32_tree(value)
        backbone.forward = compiled
        self.model.img_backbone = backbone
        initial = clone(full_state(self.model))
        flags = {n:m.fp16_enabled for n,m in self.model.named_modules() if hasattr(m,'fp16_enabled')}
        previous_save_path = self.model.save_path
        self.model.save_path = '/out/identity_text/'
        expected = torch.load(seed/'reference.pt', map_location='cpu', weights_only=False)
        frames = json.loads((capture/'index.json').read_text())['frames']
        assert len(frames) == 20
        assert all(sha256(capture/r['path']) == r['sha256'] for r in frames)
        refs = [torch.load(capture/r['path'], map_location='cpu', weights_only=False) for r in frames]
        from team_code.minddrive_b2d_agent import custom_wrap_fp16_model
        checks = []
        with torch.no_grad():
            for repeat in range(3):
                restore(self.model, initial)
                for i,frame in enumerate(refs):
                    args = clone(frame['args'])
                    _move_batch_to_cuda(args[0], 'cuda')
                    restore_rng(frame['before'])
                    custom_wrap_fp16_model(self.model)
                    actual_context = execution_context(self.model)
                    expected_context = json.loads((seed/'model_identity.json').read_text())['compile']['context']
                    assert actual_context == expected_context, 'candidate execution context changed'
                    torch.compiler.cudagraph_mark_step_begin()
                    value = self.model(*args, **frame['kwargs'])
                    if repeat == 2:
                        ck = compare(expected['outputs']['compile'][i]['outputs'], clone(outputs(value),'cpu'))
                        checks.append({k:v for k,v in ck.items() if k != 'leaves'})
                        save('/out/cache_output_gate.json', checks)
                        assert ck['exact'] and ck['finite'], (i,ck)
                if repeat == 2:
                    state_check = compare(expected['final']['compile']['model'], clone(full_state(self.model),'cpu'))
                    save('/out/cache_state_gate.json', state_check)
                    assert state_check['exact'] and state_check['finite']
        restore(self.model, initial)
        restore_rng(clone(initial,'cpu'))
        # The object head creates these scene-history fields lazily on first inference.
        removed = []
        for name in ('memory_scene_query', 'scene_memory_timestamp'):
            if name not in initial['object'] and hasattr(self.model.pts_bbox_head, name):
                delattr(self.model.pts_bbox_head, name)
                removed.append(name)
        self.model.save_path = previous_save_path
        for n,m in self.model.named_modules():
            if n in flags:
                m.fp16_enabled = flags[n]
        restored = compare(clone(initial,'cpu'), clone(full_state(self.model),'cpu'))
        save('/out/initial_restore_gate.json', dict(check=restored, removed_lazy_fields=removed))
        assert restored['exact'] and restored['finite']
        self.check_cache('startup')
        self._compile_start = {k:dict(v) for k,v in torch._dynamo.utils.counters.items()}
        save('/out/compile_counters_startup.json', self._compile_start)
        identity = json.loads(Path('/out/model_identity.json').read_text())
        identity.update(mode='compile_cache', context=actual_context, camera_threads=6,
                        cache_manifest_sha256=sha256(seed/'cache_files.json'),
                        parameter_dtypes={n:sorted({str(p.dtype) for p in m.parameters()})
                                          for n,m in self.model.named_children()},
                        initialization_restored=True, gate_outputs=20,
                        seed_reference_sha256=sha256(seed/'reference.pt'))
        save('/out/model_identity.json', identity)
        print('FROZEN_COMPILE_STARTUP_GATE_PASS 20 outputs, history, RNG, cache parameters', flush=True)

    def check_cache(self, label):
        result = config_comparison(self._cache_reference, selected(self._cache))
        save('/out/cache_'+label+'.json', result)
        assert not result['only_left'] and not result['only_right']
        assert len(result['pairs']) == 24 and all(r['selected_equal'] for r in result['pairs'])

    def run_step(self, input_data, timestamp):
        torch.compiler.cudagraph_mark_step_begin()
        return super().run_step(input_data, timestamp)

    def destroy(self):
        try:
            if hasattr(self, '_cache_reference'):
                self.check_cache('final')
                save('/out/compile_counters_final.json', {k:dict(v) for k,v in torch._dynamo.utils.counters.items()})
                save('/out/cache_files.json', [dict(path=str(p.relative_to(self._cache)),sha256=sha256(p))
                                              for p in sorted(self._cache.rglob('*')) if p.is_file()])
            if hasattr(self, '_camera_pool'):
                self._camera_pool.shutdown(wait=True)
        finally:
            super().destroy()
