"""SimLingo (direct mode) as an OverDrive program, replaying a recorded CARLA camera stream.

The released agent loads the model; each frame is the agent's input path: JPEG
round trip, crop, two image tiles, the driving prompt with speed and target
point. That part runs on the CPU; the model call predicts the waypoints and the
route. The released program runs in its own Python environment.
"""
import inspect
import json
import os
import random
import tempfile
from pathlib import Path

from overdrive import Output, Program, Request

REPO = Path(__file__).resolve().parents[3]
UPSTREAM = os.environ.get('OVERDRIVE_SIMLINGO_UPSTREAM', '/home/stark/Code/overdrive_upstream/simlingo')
FRAMES = 64


class SimLingo(Program):
    spec = 'spec.json'
    model = {}
    python = os.environ.get('OVERDRIVE_SIMLINGO_PYTHON', '/home/stark/Tools/anaconda3/envs/simlingo/bin/python')
    env = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CC='/usr/bin/gcc',
               CXX='/usr/bin/g++', PYTHONPATH=os.pathsep.join([
                   str(REPO), str(REPO / 'scripts/streaming'), str(REPO / 'research/feature_urgency'),
                   str(REPO / 'research/feature_urgency/inference_overlap'), UPSTREAM, UPSTREAM + '/team_code',
                   UPSTREAM + '/leaderboard',
                   UPSTREAM + '/scenario_runner', '/home/stark/software/carla0915/PythonAPI/carla']))

    def frame_ids(self, inputs):
        return list(range(min(FRAMES, len(json.loads((Path(inputs) / 'frames.json').read_text())))))

    def frame(self, inputs, frame_id):
        return dict(json.loads((Path(inputs) / 'frames.json').read_text())[frame_id], directory=str(inputs))

    def request(self, frame):
        return Request(tokens=[], payload=frame, frame_id=frame['frame_id'])

    # ---- the released program, as the PyTorch backend loads and calls it ----
    def load(self):
        import numpy as np
        import torch
        import extract_features as native
        import transformers.dynamic_module_utils as dynamic
        from team_code.agent_simlingo import LingoAgent
        out = Path(tempfile.mkdtemp(prefix='od_simlingo_'))
        native.ROOT = out
        dynamic.HF_MODULES_CACHE = str(out / 'hf_modules')
        os.environ['AVH_SIMLINGO_BASE_MODEL'] = str(native.BASE)
        os.environ['SAVE_PATH'] = str(out) + '/'
        # deployment numerics of the released agent
        torch.set_num_threads(24)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        agent = object.__new__(LingoAgent)
        agent.setup(str(native.CHECKPOINT) + '+deployed_stream')
        # the agent's input path on the CPU, with the direct-mode prompt
        source = inspect.getsource(native.driving_input)
        assert source.count('.cuda()') == 4 and source.count('device="cuda"') == 2
        source = source.replace('.cuda()', '').replace('device="cuda"', 'device="cpu"')
        source = source.replace('What should the ego do next?', 'Predict the waypoints.')
        ns = dict(native.driving_input.__globals__)
        exec(compile(source, '<cpu_input>', 'exec'), ns)
        from three_channel import tree
        return dict(vlm=agent.model, tokenizer=agent.tokenizer, build=ns['driving_input'], tree=tree,
                    pixels=(2, 3, 448, 448), torch=torch)

    def prepare(self, b, request):
        f = request.payload
        with b['torch'].inference_mode():
            return b['build'](f, Path(f['directory']), b['tokenizer'])

    def call(self, b, cpu):
        tree = b['tree']
        item = tree(tree(cpu, lambda x: x.pin_memory()), lambda x: x.cuda(non_blocking=True))
        value = _serialize(b['vlm'](item))
        assert len(value[0]) == 1 and len(value[1]) == 1, 'batch 1'
        return Output(tokens=[], text='', data=dict(trajectory=value[0][0], route=value[1][0], language=value[2]))

    # ---- fidelity: the original outputs, exactly ----
    def trajectory(self, out):
        return out.data

    def deviates(self, mine, reference):
        return mine != reference


def _serialize(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [_serialize(x) for x in value]
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    return value
