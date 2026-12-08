"""Conservative graph ownership diagnostic: retain all side-stream tensor results.

The retention is generic at tensor-dispatch level. It changes capture-time
allocation reuse, not the operators replayed. This is intentionally a memory
heavy correctness control, not a finished memory planner.
"""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import socc_joint_probe as probe
from experiment_utils import save, sha256
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class SideBuffers(TorchDispatchMode):
    def __init__(self, main, retain=True):
        super().__init__()
        self.main, self.tensors = main, []
        self.retain = retain

    def keep(self, value):
        if torch.is_tensor(value) and value.is_cuda:
            self.tensors.append(value)
        elif isinstance(value, (tuple,list)):
            for item in value:
                self.keep(item)
        elif isinstance(value, dict):
            for item in value.values():
                self.keep(item)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if self.retain and torch.cuda.is_current_stream_capturing() and torch.cuda.current_stream()!=self.main:
            self.keep(result)
        return result


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--stream',action='store_true')
    parser.add_argument('--plain-no-grad',action='store_true')
    parser.add_argument('--discard-side-results',action='store_true')
    opts,rest=parser.parse_known_args()
    sys.argv=[sys.argv[0]]+rest
    out=Path(rest[rest.index('--out')+1])
    native_capture=probe.fixed.capture
    captures=[]
    def capture(fn,stream,*args,**kwargs):
        # PyTorch 2.2 dispatch-mode retention of inference tensors can fail its
        # version-counter checks. No-grad retains eval math without that mode.
        owner=SideBuffers(stream,retain=not opts.discard_side_results)
        with torch.inference_mode(False), torch.no_grad(), (nullcontext() if opts.plain_no_grad else owner):
            pack=native_capture(fn,stream,*args,**kwargs)
        pack['side_buffers']=owner
        storages={x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for x in owner.tensors}
        captures.append(dict(tensors=len(owner.tensors),storage_bytes=sum(storages.values()),
                             allocated_bytes=torch.cuda.memory_allocated()))
        save(out/'capture_lifetime.json',dict(captures=captures,plain_no_grad=opts.plain_no_grad,
             discard_side_results=opts.discard_side_results,
             source_sha256=sha256(Path(__file__))))
        (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        return pack
    probe.fixed.capture=capture
    if opts.stream:
        import simlingo_branch_stream
        simlingo_branch_stream.main()
    else:
        probe.main()


if __name__=='__main__':
    main()
