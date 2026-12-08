"""Bind the preparation helper to the same RAW clock as the frozen MD worker."""
from pathlib import Path
import runpy
from types import SimpleNamespace
import baseline_preparation


def bind_clock(now_ns):
    # Local helper-module binding; the Python time module and other models stay unchanged.
    baseline_preparation.time=SimpleNamespace(monotonic_ns=now_ns)


if __name__=='__main__':
    from avh_sdk import clock
    bind_clock(clock.now_ns)
    runpy.run_path(str(Path(__file__).with_name('baseline_minddrive_retry_worker.py')),run_name='__main__')
