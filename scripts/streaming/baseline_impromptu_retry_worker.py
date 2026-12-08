"""Isolate vLLM constructor mutations from the recorded caller configuration."""
import copy
from pathlib import Path
import runpy


def isolated_constructor(constructor):
    def construct(**config):
        return constructor(**copy.deepcopy(config))
    return construct


if __name__=='__main__':
    import vllm
    vllm.LLM=isolated_constructor(vllm.LLM)
    runpy.run_path(str(Path(__file__).with_name('baseline_impromptu_worker.py')),run_name='__main__')
