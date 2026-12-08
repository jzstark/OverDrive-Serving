"""Finite real-clock stage-plan pilot, from released decoded camera frames."""
import argparse
import functools
import json
import os
from pathlib import Path
import queue
import threading
import time
import types

from flashdrive_candidate_probe import (cache_inventory, fingerprints, import_official,
    launch_config, save, set_seed, sha, tensor_identity)
from flashdrive_phase_probe import valid_traj_forward
from flashdrive_phase_backend import FlashDrivePhases
from versioned_phase_executor import PhaseExecutor


def coverage(rows, period_ns, count, budget_ns, trim_ns=0):
    """Integral of held age <= budget; startup has no held result."""
    end=count*period_ns
    points=sorted((r['publish_ns'],r['source_ns']) for r in rows if r['generated'])
    good=0
    for j,(published,source) in enumerate(points):
        until=points[j+1][0] if j+1<len(points) else end
        left=max(trim_ns,published)
        right=min(end,until,source+budget_ns)
        good+=max(0,right-left)
    return good/(end-trim_ns)


def generate_now(rule,index,interval,pending_ready):
    return not pending_ready if rule=='ingest_first' else index%interval==0


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--followup',action='store_true',help='5Hz four rules, valid mask plus complete-prefix repair')
    p.add_argument('--pressure',action='store_true',help='10Hz four-rule followup with the same complete-prefix repair')
    p.add_argument('--common-cadences',action='store_true',help='paired 5/10Hz with the same cadence catalog')
    p.add_argument('--capacity-check',action='store_true',help='10Hz followup: every 16/24/32 inputs only')
    p.add_argument('--audit-index',type=int,help='diagnostic only; exclude instrumented timings')
    a=p.parse_args()
    if a.pressure and not a.followup:p.error('--pressure requires --followup')
    if a.common_cadences and (not a.followup or a.pressure):p.error('--common-cadences requires --followup and excludes --pressure')
    if a.capacity_check and not (a.followup and a.pressure):p.error('--capacity-check requires --followup --pressure')
    a.out.mkdir(parents=True,exist_ok=False)
    import torch
    meta=json.loads((a.raw.parent/'complete.json').read_text())
    assert sha(a.raw)==meta['sha256']
    raw=torch.load(a.raw,weights_only=True,map_location='cpu')
    official=import_official(a.source)
    cache=Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    before=cache_inventory(cache);save(a.out/'cache_before.json',before)
    set_seed(2711);start=time.monotonic_ns()
    model=official.flashdrive.from_pretrained('z-lab/Alpamayo-1.5-10B')
    model._dflash_traj_forward=types.MethodType(valid_traj_forward,model)
    if a.followup:
        from flashdrive_complete_prefix import install_complete_prefix
        install_complete_prefix(model)
    helper=official.load_helper('z-lab/Alpamayo-1.5-10B')
    audit=None
    if a.audit_index is not None:
        from flashdrive_stream_audit import StreamAudit
        audit=StreamAudit(model,a.audit_index,a.out/'frame_audit.json')
    processor=helper.get_processor(model.tokenizer)
    vision_ids=[processor.tokenizer.convert_tokens_to_ids(x) for x in ('<|vision_start|>','<|vision_end|>')]
    sample=functools.partial(model.sample_trajectories_streaming,max_new_tokens=128,
        num_traj_samples=1,temperature=.6,top_p=.98,return_extra=True,
        diffusion_kwargs=dict(inference_step=8,cache_steps=[3,4,5,6],int_method='euler_with_cache'))

    def prepare(i):
        window=raw['windows'][i]
        frames=torch.stack([torch.stack([raw['frames'][key] for key in group]) for group in window['frame_keys']])
        messages=helper.create_message(frames.flatten(0,1),camera_indices=window['camera_indices'])
        tokens=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,
            continue_final_message=True,return_dict=True,return_tensors='pt')
        result=dict(tokenized_data=dict(tokens),**{k:window[k] for k in
            ('ego_history_xyz','ego_history_rot','ego_future_xyz','ego_future_rot')})
        return result if i==0 else official.convert_to_streaming_window(result,*vision_ids)

    expected=json.loads(Path('runs/streaming/flashdrive_quality_20261027/inputs/0/fingerprints.json').read_text())['streaming']
    prepared=[]
    for i in range(len(raw['windows'])):
        value=prepare(i)
        if i<24:assert fingerprints(value)==expected[i]
        prepared.append(value)
    def snapshot():return [(x.keys.cpu().clone(),x.values.cpu().clone()) for x in model._past_key_values.layers]
    def restore(state):
        for layer,(keys,values) in zip(model._past_key_values.layers,state):
            layer.keys.copy_(keys);layer.values.copy_(values)
        torch.cuda.synchronize()
    def identity(result):
        xyz,rot,extra=result
        return dict(xyz=tensor_identity(xyz),rot=tensor_identity(rot),cot=str(extra['cot'][0][0][0]))

    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        sample(data=helper.to_device(prepared[0],'cuda'))
        initial=snapshot()
        for i in (1,2):
            set_seed(2711+i);sample(data=helper.to_device(prepared[i],'cuda'))
        warm10=snapshot()
        save(a.out/'cache_after_warmup.json',cache_inventory(cache))
        record=dict(raw=meta,worker_sha256=sha(__file__),torch=torch.__version__,
            threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
            setup_ns=time.monotonic_ns()-start,contract='valid-mask variant; per-frame seed; quality unqualified',
            lease='single writer; at most one live version, no ingestion while leased; no snapshot per frame',
            source_boundary='decoded sensor frames, processor/H2D/model/collection included; video decoding excluded')
        positions=torch.arange(model.prefill_seq_length,device='cuda')
        positions=positions[~torch.isin(positions,model.streaming_cache_position)]
        def history():return [dict(keys=tensor_identity(x.keys.index_select(2,positions)),
                                   values=tensor_identity(x.values.index_select(2,positions))) for x in model._past_key_values.layers]
        summaries=[]
        strides=((2,1) if a.reverse else (1,2)) if a.common_cadences else ((1,) if a.pressure else ((2,) if a.followup else ((2,1) if a.reverse else (1,2))))
        for stride in strides:
            if stride==1:
                restore(warm10);state=warm10
            else:
                restore(initial)
                for i in (2,4):
                    set_seed(2711+i);sample(data=helper.to_device(prepared[i],'cuda'))
                state=snapshot()
            indices=list(range(3*stride,len(prepared),stride))
            period_ns=stride*100000000
            reference={}
            for i in indices:
                if audit:audit.case='reference';audit.index=i;audit.inputs(prepared[i])
                set_seed(2711+i)
                reference[i]=identity(sample(data=helper.to_device(prepared[i],'cuda')))
            ref_history=history()
            save(a.out/f'reference_{stride}.json',dict(outputs=reference,final_history=ref_history))
            adapter=FlashDrivePhases(model,sample)
            cases=[('ordinary',1),('fixed',4 if stride==1 else 2),('planned',16 if stride==1 else 3)]
            if a.common_cadences:cases=[('ordinary',1),('fixed',2),('every4',4),('planned',16)]
            if a.followup:cases.append(('ingest_first',None))
            if a.capacity_check:cases=[('every16',16),('every24',24),('every32',32)]
            if a.reverse:cases.reverse()
            for name,interval in cases:
                restore(state)
                executor=PhaseExecutor(adapter)
                q=queue.Queue(maxsize=2);stop=threading.Event();prep_rows=[]
                origin=time.monotonic_ns()+50000000
                def producer():
                    try:
                        with torch.inference_mode():
                            for j,i in enumerate(indices):
                                release=origin+j*period_ns
                                delay=release-time.monotonic_ns()
                                if delay>0:stop.wait(delay/1e9)
                                if stop.is_set():return
                                t=time.monotonic_ns();data=prepare(i);done=time.monotonic_ns()
                                item=dict(index=i,source_ns=j*period_ns,prepare_start_ns=t-origin,
                                    prepare_end_ns=done-origin,prepare_ns=done-t)
                                prep_rows.append(item)
                                while not stop.is_set():
                                    try:q.put((data,item),timeout=.1);break
                                    except queue.Full:pass
                    except BaseException as e:
                        q.put(e)
                thread=threading.Thread(target=producer,daemon=True);thread.start()
                rows=[];outputs=[]
                try:
                    for j,i in enumerate(indices):
                        item=q.get(timeout=120)
                        if isinstance(item,BaseException):raise item
                        data,prep=item;assert prep['index']==i
                        if audit:audit.case=name;audit.index=i;audit.inputs(data)
                        start=time.monotonic_ns();set_seed(2711+i)
                        data=helper.to_device(data,'cuda')
                        if name=='ordinary':result=sample(data=data)
                        else:
                            lease=executor.ingest(data,prep['source_ns'])
                            if a.followup:torch.cuda.synchronize()
                            result=executor.release(lease,generate=generate_now(name,j,interval,not q.empty()))
                        if result is not None:
                            xyz,rot,extra=result;xyz,rot=xyz.cpu(),rot.cpu()
                            outputs.append((i,(xyz,rot,extra)))
                        torch.cuda.synchronize();done=time.monotonic_ns()
                        rows.append(dict(**prep,model_start_ns=start-origin,publish_ns=done-origin,
                            service_ns=done-start,generated=result is not None))
                    thread.join(timeout=2);assert not thread.is_alive()
                finally:stop.set()
                identities=[dict(index=i,**identity(result)) for i,result in outputs]
                exact=[all(row[k]==reference[row['index']][k] for k in ('xyz','rot','cot')) for row in identities]
                hist_exact=history()==ref_history
                budgets={str(b):dict(all=coverage(rows,period_ns,len(indices),b*1000000),
                    after_1s=coverage(rows,period_ns,len(indices),b*1000000,1000000000)) for b in (400,500,1000,2000)}
                summary=dict(stride=stride,period_ms=100*stride,rule=name,generate_every=interval,
                    inputs=len(indices),outputs=len(outputs),exact_outputs=sum(exact),history_exact=hist_exact,
                    budgets=budgets,drain_ms=rows[-1]['publish_ns']/1e6,
                    observation_ms=len(indices)*period_ns/1e6,
                    max_source_lag_ms=max(r['prepare_start_ns']-r['source_ns'] for r in rows)/1e6)
                summary['equivalence_pass']=all(exact) and hist_exact
                save(a.out/f'{stride}_{name}.json',dict(rows=rows,summary=summary,outputs=identities))
                summaries.append(summary);save(a.out/'summaries.json',summaries)
                print('STREAM',stride,name,summary,flush=True)
                # A failed candidate is retained, not qualified. Other cases start
                # from an independent restored state and can still be measured.
            # Remove adapter hooks before constructing the other cadence reference.
            model._dflash_generate=adapter.original_generate
            model._dflash_prefill=adapter.original_prefill
        record['completed']=True
        record['followup']=a.followup
        record['pressure']=a.pressure
        record['common_cadences']=a.common_cadences
        record['capacity_check']=a.capacity_check
        record['diagnostic_only']=audit is not None
        if a.followup:record['prefix_source_sha256']=sha(Path(__file__).with_name('flashdrive_complete_prefix.py'))
        after=cache_inventory(cache);save(a.out/'cache_after.json',after)
        record['new_cache_records']=sorted(after.keys()-before.keys())
        record['changed_launches']=[k for k in before.keys()&after.keys() if launch_config(before[k])!=launch_config(after[k])]
        save(a.out/'complete.json',record)


if __name__=='__main__':main()
