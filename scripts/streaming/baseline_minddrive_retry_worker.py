"""Preserve tensor outputs separately while retaining the frozen B2 execution."""
from pathlib import Path
import runpy
import torch
import experiment_utils

original_save=experiment_utils.save


def save(path,value):
    if Path(path).name=='stream.json' and 'outputs' in value:
        binary=Path(path).with_suffix('.pt')
        torch.save(value['outputs'],binary)
        value={k:v for k,v in value.items() if k!='outputs'}
        value.update(outputs_file=binary.name,outputs_sha256=experiment_utils.sha256(binary))
    original_save(path,value)


if __name__=='__main__':
    experiment_utils.save=save
    runpy.run_path(str(Path(__file__).with_name('baseline_minddrive_worker.py')),run_name='__main__')
