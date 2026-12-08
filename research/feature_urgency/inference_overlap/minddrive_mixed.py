"""Untrained small-head compute proxy with native vision and completed action features."""
import time

import torch

from experiment_utils import clone,compare,outputs,restore,save,state
from minddrive_pipeline import finish


def mixed(out,model,prepared,histories):
    with torch.inference_mode():
        torch.manual_seed(17)
        head=torch.nn.Sequential(torch.nn.Linear(2817,64),torch.nn.ReLU(),torch.nn.Linear(64,1)).cuda().eval()
        for p in head.parameters(): p.requires_grad_(False)
        original=model.lm_head.inference_waypoints
        holder={}
        def capture(*args,**kwargs):
            result=original(*args,**kwargs)
            holder['feature']=result.detach().float().reshape(1,-1).clone()
            return result
        model.lm_head.inference_waypoints=capture
        records=[]
        reference=None
        for repeat in range(3):
            for mode in (['serial','overlap'] if repeat%2==0 else ['overlap','serial']):
                restore(model,histories[1])
                data=clone(prepared[2:11])
                side=torch.cuda.Stream()
                main=torch.cuda.current_stream()
                values=[]
                frames=[]
                cache=None
                next_features=None
                torch.cuda.synchronize()
                origin=time.perf_counter()
                for uid,(metas,datum) in enumerate(data):
                    release_ms=uid*50
                    delay=release_ms/1000-(time.perf_counter()-origin)
                    if delay>0: time.sleep(delay)
                    begin=(time.perf_counter()-origin)*1000
                    if next_features is None:
                        features=model.extract_feat(datum['img'])
                        ready=torch.cuda.Event();ready.record();ready.synchronize()
                    else:
                        features=next_features
                        main.wait_event(next_ready)
                        next_features=None
                    if mode=='overlap' and uid+1<len(data):
                        delay=(uid+1)*.05-(time.perf_counter()-origin)
                        if delay>0: time.sleep(delay)
                        side.wait_stream(main)
                        with torch.cuda.stream(side):
                            next_features=model.extract_feat(data[uid+1][1]['img'])
                            next_ready=torch.cuda.Event();next_ready.record()
                    if uid%3==0:
                        result=finish(model,metas,datum,features)
                        value=outputs(result)
                        main.synchronize()
                        cache=dict(uid=uid,release_ms=release_ms,
                                   completed_ms=(time.perf_counter()-origin)*1000,feature=holder['feature'])
                        cache_uid=uid
                        head_ms=None
                    else:
                        assert cache is not None and cache['completed_ms']<=(time.perf_counter()-origin)*1000
                        assert cache['uid']<uid
                        visual=features.float().mean(dim=(1,3,4))
                        # Relative observation age is identical across execution modes.
                        age=visual.new_tensor([[(release_ms-cache['release_ms'])/1000]])
                        inputs=torch.cat([visual,cache['feature'],age],dim=-1)
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        a.record();value=head(inputs);b.record();b.synchronize()
                        head_ms=a.elapsed_time(b)
                        cache_uid=cache['uid']
                    completed=(time.perf_counter()-origin)*1000
                    values.append(clone(value))
                    frames.append(dict(uid=uid,kind='big' if uid%3==0 else 'small_proxy',
                                       release_ms=release_ms,started_ms=begin,completed_ms=completed,
                                       cache_uid=cache_uid,head_gpu_ms=head_ms,
                                       cache_age_at_completion_ms=completed-cache['release_ms']))
                torch.cuda.synchronize()
                total=(time.perf_counter()-origin)*1000
                snapshot=state(model)
                if reference is None:
                    reference=(clone(values),clone(snapshot))
                checks=dict(values=compare(reference[0],values),state=compare(reference[1],snapshot))
                record=dict(mode=mode,repeat=repeat,total_ms=total,frames=frames,checks=checks)
                records.append(record)
                print('MIXED',mode,repeat,round(total,2),checks['values']['exact'],checks['state']['exact'],flush=True)
                save(out/'mixed.json',dict(rows=records,head_parameters=sum(p.numel() for p in head.parameters()),
                      head_shape=[2817,64,1],trained=False,
                      input='current native full visual encoder mean + last completed native action features + relative observation age',
                      scope='fixed work 3 big + 6 small; full visual cost included; not an anomaly quality evaluation'))
        model.lm_head.inference_waypoints=original
