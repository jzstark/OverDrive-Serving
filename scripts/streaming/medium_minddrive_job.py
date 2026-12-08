"""E1 candidate binding; retain the original 24-point worker unchanged."""
import argparse
import json
from pathlib import Path

from interaction_minddrive_job import program as base_program
from agent_search_loop import evaluate
from agent_pilot_loop import save

AXES = dict(token=[0, 1], camera=[0, 1, 3, 6], half=[0, 1], compile=[0, 1],
            torch_threads=[24, 2], opencv_threads=[32, 1])


def program(options):
    if set(options)!=set(AXES) or any(type(options[k]) is not int or options[k] not in vs for k,vs in AXES.items()):
        raise ValueError('options outside E1 registered domain')
    # Reuse the old implementation, extending the native pool-size parameter.
    base = {k:options[k] for k in ('token', 'camera', 'half', 'compile')}
    base['camera'] = 0
    text = base_program(base)
    return text + '''
OPTIONS.update(%r)
_setup_tools = setup

def setup(context):
    import cv2
    import torch
    torch.set_num_threads(OPTIONS['torch_threads'])
    cv2.setNumThreads(OPTIONS['opencv_threads'])
    _setup_tools(context)
''' % options


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--options', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    text = program(json.loads(a.options))
    task = json.loads(a.task.read_text())
    a.out.mkdir()
    path = a.out/'program.py'
    path.write_text(text)
    data, execution, error = evaluate(task, Path(task['source']), path, a.out/'evaluation', 900)
    save(a.out/'execution.json', execution)
    if error:
        raise RuntimeError(error)
    save(a.out/'complete.json', dict(records=len(data['records']), load_s=data['load_s'], setup_s=data['setup_s']))


if __name__ == '__main__':
    main()
