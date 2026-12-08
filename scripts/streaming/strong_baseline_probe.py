"""Same-process paired strong-baseline study; optional one-plan memory process."""
import argparse
import gc
import inspect
import json
from pathlib import Path
import random
import textwrap
import time
import types

import simlingo_fixed_modules as fixed
import torch
from branch_lifetime_probe import SideBuffers
from experiment_utils import clone, compare, save, sha256
from simlingo_interference_probe import install_lora, install_position
from strong_projection import VARIANTS, install, restore, synthetic


def memory():
    return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                peak=torch.cuda.max_memory_allocated())


def capture(fn,stream,pool=None,markers=None,layers=None):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2): fn()
    stream.synchronize()
    owner = SideBuffers(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(),owner,torch.cuda.graph(graph,stream=stream):
        output = fn()
    return dict(graph=graph,output=output,side_buffers=owner)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variants',nargs='+',choices=VARIANTS,required=True)
    p.add_argument('--frames',type=int,default=8)
    p.add_argument('--prompt',choices=['direct','descriptive'],default='direct')
    p.add_argument('--repeats',type=int,default=21)
    p.add_argument('--stream-frames',type=int,default=8)
    p.add_argument('--stream-repeats',type=int,default=21)
    p.add_argument('--periods',type=float,nargs='+',default=[0,50])
    p.add_argument('--trace',action='store_true')
    a=p.parse_args()
    assert a.frames>=a.stream_frames and len(a.variants)==len(set(a.variants))
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2); torch.manual_seed(17); random.seed(17)
    fixed.capture=capture
    with torch.no_grad():
        save(a.out/'synthetic.json',synthetic())
        import extract_features as native
        import transformers.dynamic_module_utils as dynamic
        native.ROOT=a.out
        dynamic.HF_MODULES_CACHE=str(a.out/'hf_modules')
        model,proc=native.load_model()
        tokenizer=proc.tokenizer if hasattr(proc,'tokenizer') else proc
        path=fixed.ROOT/'research/feature_urgency/artifacts/pilot/town01_route_00_avoid/frames.json'
        source_rows=json.loads(path.read_text())[:a.frames]
        assert len(source_rows)==a.frames
        build=native.driving_input
        if a.prompt=='direct':
            src=textwrap.dedent(inspect.getsource(build)); assert src.count('What should the ego do next?')==1
            ns=dict(build.__globals__)
            exec(compile(src.replace('What should the ego do next?','Predict the waypoints.'),'<direct>', 'exec'),ns)
            build=ns['driving_input']
        examples=[build(r,path.parent,tokenizer) for r in source_rows]
        native_refs=[clone(model(ex),'cpu') for ex in examples]
        install_lora(model)
        position_owner=install_position(model)
        head=model.language_model.model.base_model.model.lm_head
        head.forward=types.MethodType(lambda self,x:x.new_empty((*x.shape[:-1],0)),head)
        for ex,ref in zip(examples,native_refs):
            ck=compare(ref,clone(model(ex),'cpu')); assert ck['exact'] and ck['finite']
        sources=[Path(__file__),Path(__file__).with_name('strong_projection.py'),Path(fixed.__file__),
                 Path(__file__).with_name('branch_patterns.py'),Path(__file__).with_name('branch_lifetime_probe.py'),
                 Path(__file__).with_name('simlingo_interference_probe.py'),Path(native.__file__)]
        for path_source in sources:
            (a.out/path_source.name).write_bytes(path_source.read_bytes())
        save(a.out/'provenance.json',dict(args={**vars(a),'out':str(a.out)},torch=torch.__version__,
             cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),checkpoint_sha256=sha256(native.CHECKPOINT),
             sources={str(s):sha256(s) for s in sources},
             inputs=[dict(row=r,image_sha256=sha256(path.parent/r['image'])) for r in source_rows]))
        main,side=torch.cuda.Stream(),torch.cuda.Stream()
        encoder=model.vision_model.image_encoder.model
        extract=encoder.extract_feature
        pixels=examples[0].camera_images.reshape(-1,3,448,448).clone()
        vp=capture(lambda:extract(pixels),main)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        mem=[dict(stage='shared_model_inputs_vision',**memory())]
        banks,owners,refs,checks={},[],{},{}
        native_forward=model.language_model.forward
        for variant in a.variants:
            model.language_model.forward=native_forward
            t=time.perf_counter()
            originals=install(model,variant,side)
            owners.append(originals)
            torch.cuda.synchronize()
            build_ms=(time.perf_counter()-t)*1000
            refs[variant]=[clone(model(ex),'cpu') for ex in examples]
            native_checks=[compare(r,v) for r,v in zip(native_refs,refs[variant])]
            assert all(c['finite'] for c in native_checks)
            bank=fixed.LanguageGraphs(model,main); bank.pool=None
            model.language_model.forward=bank
            graph_checks=[]
            with torch.cuda.stream(main):
                for ex,ref in zip(examples,refs[variant]):
                    out=model(ex); main.synchronize()
                    ck=compare(ref,clone(out,'cpu')); assert ck['exact'] and ck['finite'],(variant,ck)
                    graph_checks.append(ck)
            bank.allow_build=False
            banks[variant]=bank
            restore(originals)
            model.language_model.forward=native_forward
            gc.collect(); torch.cuda.synchronize()
            mem.append(dict(stage=variant,pack_ms=build_ms,shapes=[list(k[0]) for k in bank.packs],**memory()))
            checks[variant]=dict(native=native_checks,graph_vs_own_eager=graph_checks)
            save(a.out/'checks.json',checks); save(a.out/'memory.json',mem)
            print('READY',variant,'native exact',sum(c['exact'] for c in native_checks),'/',a.frames,mem[-1],flush=True)
        # Preserve fixed input contents for the isolated graph comparison.
        rows=[]
        for rep in range(a.repeats):
            order=[(v,k) for v,b in banks.items() for k in b.packs]
            random.shuffle(order)
            for v,key in order:
                pack=banks[v].packs[key]
                with torch.cuda.stream(main):
                    s,e=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    s.record(); pack['graph'].replay(); e.record()
                e.synchronize()
                rows.append(dict(repeat=rep,variant=v,length=key[0][1],ms=s.elapsed_time(e)))
        save(a.out/'graph_timings.json',rows)
        def trial(variant,period,rep):
            bank=banks[variant]
            model.language_model.forward=bank
            results=[]
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            with torch.cuda.stream(main):
                for i,ex in enumerate(examples[:a.stream_frames]):
                    delay=period*i/1000-(time.perf_counter()-start)
                    if delay>0: time.sleep(delay)
                    dispatch=(time.perf_counter()-start)*1000
                    s,e=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    s.record(); pixels.copy_(ex.camera_images.reshape(pixels.shape)); vp['graph'].replay(); e.record()
                    encoder.extract_feature=lambda x:vp['output']
                    bank.calls=[]; bank.step_events=[]; bank.measure_steps=True
                    out=model(ex)
                    end=torch.cuda.Event();end.record();end.synchronize()
                    completion=(time.perf_counter()-start)*1000
                    results.append(dict(index=i,release_ms=i*period,dispatch_ms=dispatch,completion_ms=completion,
                        latency_ms=completion-i*period,vision_ms=s.elapsed_time(e),
                        language_ms=sum(s.elapsed_time(e) for s,e in bank.step_events),
                        forward_lengths=list(bank.calls),output=out))
            total=(time.perf_counter()-start)*1000
            peak=memory()
            encoder.extract_feature=extract; bank.measure_steps=False
            for r in results:
                got=clone(r.pop('output'),'cpu')
                r['check']=compare(refs[variant][r['index']],got)
                r['vs_native']=compare(native_refs[r['index']],got)
                assert r['check']['exact'] and r['check']['finite']
            return dict(variant=variant,period_ms=period,repeat=rep,total_ms=total,frames=results,memory=peak)
        for variant in a.variants:
            trial(variant,0,-1)
        streams=[]
        if a.trace: torch.cuda.cudart().cudaProfilerStart()
        for rep in range(a.stream_repeats):
            periods=list(a.periods);random.shuffle(periods)
            for period in periods:
                order=list(a.variants);random.shuffle(order)
                for variant in order:
                    with torch.cuda.nvtx.range('STRONG|%s|%s|%s'%(variant,period,rep)):
                        row=trial(variant,period,rep)
                    streams.append(row)
                save(a.out/'streams.json',streams)
            print('ROUND',rep,[(x['variant'],round(x['total_ms'],2)) for x in streams[-len(a.variants):]],flush=True)
        if a.trace:torch.cuda.cudart().cudaProfilerStop()
        save(a.out/'complete.json',dict(graph_samples=len(rows),streams=len(streams),outputs=len(streams)*a.stream_frames,
            variants=a.variants,scope='GPU-ready native generation, no CPU image preprocessing/H2D timing. Each plan equals its own eager reference; native differences remain quality-unqualified.'))
        print('PASS',len(streams),'streams',len(streams)*a.stream_frames,'outputs vs own eager; native exactness separate',flush=True)


if __name__=='__main__':main()
