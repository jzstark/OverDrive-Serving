"""SafeAuto (Video-LLaVA, BDD-X) as an OverDrive program.

One request is one driving clip: its videos are prepared once (the random flip
advances Python's RNG, which the next request reads) and three related questions
are answered in one conversation. Inputs: a JSON file with `sample_ids`, e.g.
runs/streaming/g4_delivery_20261116/certificate_spec.json.
"""
import json
import os
import random
import sys
from pathlib import Path

from overdrive import Output, Program, Request

DATA = json.loads(Path(os.environ.get('OVERDRIVE_SAFEAUTO_SPEC', Path(__file__).resolve().parents[3] / 'runs/streaming/g4_delivery_20261116/certificate_spec.json')).read_text())
UPSTREAM = Path(DATA['upstream'])
SEED = 3010


class SafeAuto(Program):
    spec = 'spec.json'
    model = dict(model=DATA['model_path'])
    _rows = None

    def frame_ids(self, inputs):
        return [str(s) for s in json.loads(Path(inputs).read_text())['sample_ids']]

    def frame(self, inputs, frame_id):
        if self._rows is None:
            self._rows = {str(r['id']): r for r in json.loads(Path(DATA['conversation']).read_text())}
        return self._rows[str(frame_id)]

    def request(self, frame):
        return Request(tokens=[], payload=frame, frame_id=str(frame['id']))

    # ---- the released program, loaded and called by the PyTorch backend ----
    def load(self):
        os.chdir(UPSTREAM)
        sys.path.insert(0, str(UPSTREAM))
        import numpy as np
        import torch
        from llava.mm_utils import get_model_name_from_path
        from llava.model.builder import load_pretrained_model
        from llava.utils import disable_torch_init
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        disable_torch_init()
        tokenizer, model, processor, _ = load_pretrained_model(
            DATA['model_path'], None, get_model_name_from_path(DATA['model_path']), False, False, device='cuda')
        model.eval()
        return dict(model=model, tokenizer=tokenizer, video=processor['video'],
                    decoder=model.get_model(), layers=model.get_model().layers)

    def call(self, bundle, request):
        import numpy as np
        import torch
        from llava.constants import X_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import KeywordsStoppingCriteria, tokenizer_X_token
        row, model, tok, video = request.payload, bundle['model'], bundle['tokenizer'], bundle['video']
        seed = SEED + int(row['id'])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            pixels = [video(str(UPSTREAM / v), return_tensors='pt')['pixel_values'] for v in row['video']]
            images = [[[p.to(model.device, dtype=torch.float16) for p in pixels]], ['video']]
            conv = conv_templates['driving'].copy()
            answers, tokens = [], []
            for qi in (0, 2, 4):
                conv.append_message(conv.roles[0], row['conversations'][qi]['value'])
                conv.append_message(conv.roles[1], None)
                ids = tokenizer_X_token(conv.get_prompt(), tok, X_TOKEN_INDEX['VIDEO'],
                                        return_tensors='pt').unsqueeze(0).cuda()
                stop = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
                out = model.generate(ids, images=images, do_sample=False, temperature=0., max_new_tokens=512,
                                     use_cache=True, stopping_criteria=[KeywordsStoppingCriteria([stop], tok, ids)])
                answer = tok.decode(out[0, ids.shape[1]:]).strip().replace('</s>', '')
                conv.messages[-1][-1] = answer
                answers.append(answer)
                tokens += out[0, ids.shape[1]:].tolist()
        return Output(tokens=tokens, text='\n'.join(answers), data=dict(answers=answers))

    # ---- fidelity: a clip deviates if any of its answers changes ----
    def trajectory(self, out):
        return out.data.get('answers')

    def deviates(self, answers, reference):
        return answers != reference
