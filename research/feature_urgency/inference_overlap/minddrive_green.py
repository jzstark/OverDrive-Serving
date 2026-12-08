"""Bounded resource-partition check on the best eager MindDrive pair."""
import ctypes
from pathlib import Path

import torch

from experiment_utils import compare,save
from minddrive_stages import capture_groups,measure_pair,operation


def green(out,model,prepared,histories):
    lib=ctypes.CDLL(str(Path(__file__).parent/'artifacts/green_context_bridge.so'))
    lib.overlap_create.argtypes=[ctypes.c_uint,ctypes.POINTER(ctypes.c_uint64)]
    rows=[]
    with torch.inference_mode():
        captured=capture_groups(model,prepared,histories)
        a,ar=operation(captured[3]['vision_block'])
        b,br=operation(captured[2]['object_block'])
        for split in [0,96,64]:
            handles=(ctypes.c_uint64*4)()
            if split:
                status=lib.overlap_create(split,handles)
                assert status==0,('create',status)
                sa=torch.cuda.ExternalStream(handles[0]);sb=torch.cuda.ExternalStream(handles[1])
            else:
                sa,sb=torch.cuda.Stream(),torch.cuda.Stream()
            streams=[torch.cuda.current_stream(),sa,sb]
            torch.cuda.synchronize()
            with torch.cuda.stream(sa): ya=a()
            with torch.cuda.stream(sb): yb=b()
            sa.synchronize();sb.synchronize()
            check=dict(a=compare(ar,ya),b=compare(br,yb))
            assert check['a']['exact'] and check['b']['exact'],check
            for mode in ['A','B','serial','parallel']:
                for _ in range(5): measure_pair(a,b,mode,streams)
            for repeat in range(3):
                modes=['A','B','serial','parallel']
                modes=modes[repeat:]+modes[:repeat]
                for mode in modes:
                    samples=[measure_pair(a,b,mode,streams) for _ in range(20)]
                    rows.append(dict(split_sm=list(handles)[2:] if split else 'unrestricted',repeat=repeat,mode=mode,
                                     samples=samples,check=check))
            save(out/'green.json',rows)
            del streams,sa,sb
            torch.cuda.synchronize()
            if split: assert lib.overlap_destroy()==0
    print('GREEN complete',len(rows),flush=True)
