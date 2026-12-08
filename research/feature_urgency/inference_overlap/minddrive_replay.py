"""Real GPU execution under synthetic periodic release of existing camera inputs."""
import statistics
import time

import torch

from experiment_utils import clone, compare, outputs, restore, save, state
from minddrive_pipeline import PendingVision, finish
from scheduling import freshness


def streaming(model,prepared,initial,mode,hz,k,count=64):
    restore(model,initial)
    torch.cuda.synchronize()
    main=torch.cuda.current_stream()
    vision_stream=torch.cuda.Stream()
    current=None
    following=None
    pending_uid=None
    arrivals=0
    replaced=[]
    admitted=[]
    completed=[]
    snapshots=[]
    publications=[]
    last_published=-1
    period=1000/hz
    window=count*period
    origin=time.perf_counter()

    def now():
        return (time.perf_counter()-origin)*1000

    def poll():
        nonlocal arrivals,pending_uid
        t=now()
        while arrivals<count and arrivals*period<=t:
            uid=arrivals
            arrivals+=1
            if uid%k==0:
                if pending_uid is not None:
                    replaced.append(pending_uid)
                pending_uid=uid

    def take():
        nonlocal pending_uid
        if pending_uid is None or now()>=window:
            return None
        uid=pending_uid
        pending_uid=None
        metas,data=clone(prepared[uid+2])
        job=dict(uid=uid,release_ms=uid*period,admitted_ms=now(),metas=metas,data=data)
        admitted.append(uid)
        return job

    def start_vision(job,bounded):
        vision_stream.wait_stream(main)
        if bounded:
            job['pending']=PendingVision(model,job['data']['img'],vision_stream)
            job['pending'].advance()
        else:
            with torch.cuda.stream(vision_stream):
                job['features']=model.extract_feat(job['data']['img'])
                job['ready']=torch.cuda.Event()
                job['ready'].record()

    def tail_hook(module=None,args=None):
        nonlocal following
        poll()
        if mode!='serial' and following is None:
            following=take()
            if following is not None:
                start_vision(following,bounded=mode=='groups')
        if following is not None and 'pending' in following:
            following['pending'].advance()

    while True:
        poll()
        if current is None:
            current=take()
            if current is not None:
                start_vision(current,bounded=False)
            elif now()>=window:
                break
            else:
                time.sleep(0.001)
                continue
        if 'pending' in current:
            current['features']=current['pending'].drain()
            current['ready']=current['pending'].event
            del current['pending']
        while not current['ready'].query():
            poll()
            time.sleep(0.001)
        main.wait_event(current['ready'])
        tail_hook()
        handles=[]
        if mode!='serial':
            for name,module in model.named_modules():
                if ('.transformer.query_decoder._layers.' in name and name.rsplit('.',1)[-1].isdigit()) or (
                    name.startswith('lm_head.base_model.model.model.layers.') and name.rsplit('.',1)[-1].isdigit()):
                    handles.append(module.register_forward_pre_hook(tail_hook))
        result=finish(model,current['metas'],current['data'],current['features'])
        for h in handles:
            h.remove()
        event=torch.cuda.Event()
        event.record(main)
        event.synchronize()
        done=now()
        row={key:current[key] for key in ('uid','release_ms','admitted_ms')}
        row.update(completed_ms=done,latency_ms=done-current['release_ms'],published_ms=done)
        completed.append(row)
        snapshots.append((outputs(result),state(model)))
        if done<window and current['uid']>last_published:
            publications.append(row)
            last_published=current['uid']
        current=following
        following=None
    drain_ms=now()-window
    return dict(mode=mode,hz=hz,k=k,window_ms=window,arrived=arrivals,
                rule_selected=list(range(0,count,k)),admitted=admitted,replaced=replaced,
                pending_at_end=pending_uid,completed=completed,publications=publications,
                freshness=freshness(publications,window),drain_ms=max(0,drain_ms)),snapshots


def check_oracle(model,prepared,initial,result,snapshots):
    restore(model,initial)
    rows=[]
    for uid,(candidate,candidate_state) in zip(result['admitted'],snapshots):
        metas,data=clone(prepared[uid+2])
        native=model.simple_test(metas,**data)
        torch.cuda.synchronize()
        rows.append(dict(uid=uid,output=compare(outputs(native),candidate),state=compare(state(model),candidate_state)))
    assert len(rows)==len(result['completed'])==len(result['admitted'])
    return rows


def replay(out,model,prepared,histories):
    rows=[]
    settings=[(20,2,['serial','module','groups']), (10,2,['serial','groups']),
              (20,8,['serial','groups'])]
    with torch.inference_mode():
        for repeat in range(3):
            for hz,k,modes in settings:
                modes=modes[repeat%len(modes):]+modes[:repeat%len(modes)]
                for mode in modes:
                    result,snapshots=streaming(model,prepared,histories[1],mode,hz,k)
                    result['repeat']=repeat
                    result['oracle']=check_oracle(model,prepared,histories[1],result,snapshots)
                    rows.append(result)
                    print('E4',repeat,hz,k,mode,'published',len(result['publications']),
                          'age',round(result['freshness']['mean_age_ms'] or 0,2),
                          'exact',all(r['output']['exact'] and r['state']['exact'] for r in result['oracle']),flush=True)
                    save(out/'e4.json',rows)


def run_replay(mode,out,runtime,model,prepared,refs,histories):
    if mode=='replay':
        replay(out,model,prepared,histories)
    else:
        from minddrive_mixed import mixed
        mixed(out,model,prepared,histories)
