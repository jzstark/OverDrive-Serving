"""Apply already implemented pipeline tools through the fixed external evaluator."""
import argparse
import json
from pathlib import Path
from agent_search_loop import evaluate
from agent_pilot_loop import save
from interaction_spaces import validate


def program(options):
    validate('minddrive',options)
    return '''from concurrent.futures import ThreadPoolExecutor
from image_execution import ImagePreparationRewrite
from token_execution import freeze_token_registration

OPTIONS = %r

def setup(context):
    import torch
    transforms = context['pipeline'].transforms
    if OPTIONS['token']:
        freeze_token_registration(transforms)
    if OPTIONS['camera']:
        index = next(i for i,t in enumerate(transforms) if type(t).__name__ == 'ResizeCropFlipRotImage')
        original = transforms[index]
        assert not original.training and original.data_aug_conf['rot_lim'] == (0., 0.)
        wrapper = object.__new__(ImagePreparationRewrite)
        wrapper.original = original
        wrapper.pool = ThreadPoolExecutor(max_workers=OPTIONS['camera'])
        transforms[index] = wrapper
    if OPTIONS['half'] or OPTIONS['compile']:
        backbone = context['model'].img_backbone
        if OPTIONS['half']: backbone.half()
        forward = backbone.forward
        if OPTIONS['compile']: forward = torch.compile(forward, mode='reduce-overhead')
        def wrapped(x):
            with torch.autocast('cuda', dtype=torch.float16):
                value = forward(x.half() if OPTIONS['half'] else x)
            return type(value)(v.float() for v in value) if isinstance(value,(list,tuple)) else value.float()
        backbone.forward = wrapped

def run(context, request):
    return context['agent'].run_step(request['input_data'], request['timestamp'])
''' % options


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True)
    p.add_argument('--options',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir();task=json.loads(a.task.read_text())
    path=a.out/'program.py';path.write_text(program(json.loads(a.options)))
    data,execution,error=evaluate(task,Path(task['source']),path,a.out/'evaluation',900)
    save(a.out/'execution.json',execution)
    if error:raise RuntimeError(error)
    save(a.out/'complete.json',dict(records=len(data['records']),load_s=data['load_s'],setup_s=data['setup_s']))


if __name__=='__main__':main()
