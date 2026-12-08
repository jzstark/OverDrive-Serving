"""Real current-frame language/action and next-frame vision, disjoint SM pools."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import torch
from experiment_utils import clone,compare,save
from strong_baseline_probe import capture


def run(model,examples,activate,predict,extract,pixels,vision,out,bridge,native_forward=None,greedy=None,no_kv=False,reverse=False):
    lib=C.CDLL(str(bridge));lib.overlap_create.argtypes=[C.c_uint,C.POINTER(C.c_uint64)]
    activate('no_kv' if no_kv else 'kv');predict(examples[0]);torch.cuda.synchronize()
    next_pixels=examples[1].camera_images.reshape(pixels.shape).clone()
    other=capture(lambda:extract(next_pixels),torch.cuda.Stream())
    other['graph'].replay();torch.cuda.synchronize()
    ref_b=clone(other['output']);ref_a=clone(model(examples[0]))
    rows=[]
    for split in ((0,32,64,96) if reverse else (0,96,64,32)):
        handles=(C.c_uint64*4)()
        if split:
            code=lib.overlap_create(split,handles);assert code==0,(split,code)
            sa,sb=[torch.cuda.ExternalStream(handles[i]) for i in range(2)]
        else:sa,sb=torch.cuda.Stream(),torch.cuda.Stream()
        if native_forward is not None:
            from simlingo_kv_probe import CachedForward
            from simlingo_fixed_modules import LanguageGraphs
            llm=model.language_model;llm.forward=native_forward
            bank=LanguageGraphs(model,sa) if no_kv else CachedForward(llm,'fixed_graph_language',capture_stream=sa)
            if not no_kv:bank.native=LanguageGraphs(model,sa)
            llm.forward=bank
            def generate(*args,**kwargs):
                bank.reset();value=greedy(*args,**kwargs);bank.generation=False;return value
            llm.greedy_sample=greedy if no_kv else generate
            other=capture(lambda:extract(next_pixels),sb)
            for _ in range(2):
                model(examples[0]);other['graph'].replay()
            torch.cuda.synchronize();bank.allow_build=False
            if not no_kv:bank.native.allow_build=False
        for repeat in range(6):
            for mode in (('serial','parallel') if repeat%2==0 else ('parallel','serial')):
                torch.cuda.synchronize()
                start,ae,be=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                start.record(sa);sb.wait_event(start)
                if mode=='parallel':
                    with torch.cuda.stream(sb):other['graph'].replay();be.record()
                with torch.cuda.stream(sa):
                    value=model(examples[0]);ae.record()
                if mode=='serial':
                    sb.wait_event(ae)
                    with torch.cuda.stream(sb):other['graph'].replay();be.record()
                torch.cuda.synchronize()
                ca,cb=compare(ref_a,value),compare(ref_b,other['output'])
                assert ca['exact'] and cb['exact'],(ca,cb)
                rows.append(dict(split=list(handles)[2:] if split else [128,128],mode=mode,repeat=repeat,
                    language_action_ms=start.elapsed_time(ae),vision_finish_ms=start.elapsed_time(be),
                    total_ms=max(start.elapsed_time(ae),start.elapsed_time(be)),checks=[ca,cb]))
                save(out/'green_pair.json',rows)
        if native_forward is not None:
            llm.forward=native_forward;llm.greedy_sample=greedy
            del bank,other
        del sa,sb
        torch.cuda.synchronize()
        if split:assert lib.overlap_destroy()==0
    save(out/'green_pair_identity.json',dict(bridge_sha256=hashlib.sha256(Path(bridge).read_bytes()).hexdigest(),
        scope='actual current-frame full language/action vs next-frame full vision; simultaneous ready, prepared inputs; not continuous arrivals',
        current_input=0,next_input=1,no_kv=no_kv,reverse=reverse,disjoint_partitions=native_forward is not None,recaptured_in_green_context=native_forward is not None))
