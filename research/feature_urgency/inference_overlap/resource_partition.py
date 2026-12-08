"""Bounded SM allocation check; compare every split against unrestricted execution."""
import ctypes
from pathlib import Path

import torch

from experiment_utils import compare, save, sha256
from minddrive_stages import measure_pair


def run(out,cases,reverse=False):
    path=Path(__file__).parent/'artifacts/green_context_bridge.so'
    lib=ctypes.CDLL(str(path))
    lib.overlap_create.argtypes=[ctypes.c_uint,ctypes.POINTER(ctypes.c_uint64)]
    rows=[]
    for names in [('vision_w1','decision_attention'),('vision_w3','vision_rope_window')]:
        a,b=[cases.items[n] for n in names]
        for split in ([64,112,96,0] if reverse else [0,96,112,64]):
            handles=(ctypes.c_uint64*4)()
            if split:
                status=lib.overlap_create(split,handles)
                assert status==0,(split,status)
                sa,sb=torch.cuda.ExternalStream(handles[0]),torch.cuda.ExternalStream(handles[1])
            else:sa,sb=torch.cuda.Stream(),torch.cuda.Stream()
            streams=[torch.cuda.current_stream(),sa,sb]
            with torch.cuda.stream(sa):ya=a['call']()
            with torch.cuda.stream(sb):yb=b['call']()
            torch.cuda.synchronize()
            check=dict(a=compare(a['reference'],ya),b=compare(b['reference'],yb))
            assert check['a']['exact'] and check['b']['exact']
            for _ in range(4):measure_pair(a['call'],b['call'],'parallel',streams)
            for repeat in range(5):
                modes=['A','B','serial','parallel']
                if repeat%2:modes.reverse()
                for mode in modes:
                    samples=[measure_pair(a['call'],b['call'],mode,streams) for _ in range(5)]
                    rows.append(dict(a=names[0],b=names[1],split_sm=list(handles)[2:] if split else [128,128],
                                     partitioned=bool(split),repeat=repeat,mode=mode,samples=samples,check=check))
            save(out/'partition.json',rows)
            print('PARTITION',names,split,flush=True)
            del streams,sa,sb,ya,yb
            torch.cuda.synchronize()
            if split:assert lib.overlap_destroy()==0
    save(out/'partition_source.json',dict(bridge_sha=sha256(path),script_sha=sha256(__file__),
         scope='eager single-operation pairs; direct full-SM baseline in same process; not graph replay'))
