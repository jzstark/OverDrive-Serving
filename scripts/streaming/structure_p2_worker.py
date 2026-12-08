"""P2 single-cadence fresh-period query, using the established numeric replay gate."""
import argparse
import functools
import json
import os
from pathlib import Path
import queue
import threading
import time
import types

from flashdrive_candidate_probe import cache_inventory,import_official,launch_config,save,set_seed,sha,tensor_identity
from flashdrive_complete_prefix import install_complete_prefix
from flashdrive_phase_backend import FlashDrivePhases
from flashdrive_phase_probe import valid_traj_forward
from flashdrive_phase_stream import coverage
from history_confirmation_metrics import compare_numeric


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stride',type=int,required=True)
    p.add_argument('--rule',choices=['ordinary','fixed','every4','planned','ingest_first'],required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(24);torch.set_num_interop_threads(24)
    meta=json.loads((a.raw.parent/'complete.json').read_text());assert sha(a.raw)==meta['sha256']
    raw=torch.load(a.raw,weights_only=True,map_location='cpu');count=len(raw['windows'])
    assert a.stride>=1 and count//a.stride>=8
    official=import_official(a.source);cache=Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    set_seed(2711);begin=time.monotonic_ns()
    model=official.flashdrive.from_pretrained('z-lab/Alpamayo-1.5-10B')
    model._dflash_traj_forward=types.MethodType(valid_traj_forward,model);install_complete_prefix(model)
    helper=official.load_helper('z-lab/Alpamayo-1.5-10B');processor=helper.get_processor(model.tokenizer)
    ids=[processor.tokenizer.convert_tokens_to_ids(t) for t in ('<|vision_start|>','<|vision_end|>')]
    sample=functools.partial(model.sample_trajectories_streaming,max_new_tokens=128,num_traj_samples=1,
        temperature=.6,top_p=.98,return_extra=True,
        diffusion_kwargs=dict(inference_step=8,cache_steps=[3,4,5,6],int_method='euler_with_cache'))
    def prepare(i):
        w=raw['windows'][i]
        frames=torch.stack([torch.stack([raw['frames'][k] for k in group]) for group in w['frame_keys']])
        messages=helper.create_message(frames.flatten(0,1),camera_indices=w['camera_indices'])
        tokens=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,
            continue_final_message=True,return_dict=True,return_tensors='pt')
        data=dict(tokenized_data=dict(tokens),**{k:w[k] for k in ('ego_history_xyz','ego_history_rot','ego_future_xyz','ego_future_rot')})
        return official.convert_to_streaming_window(data,*ids) if i else data
    def identity(result):
        xyz,rot,extra=result
        return dict(xyz=tensor_identity(xyz),rot=tensor_identity(rot),cot=str(extra['cot'][0][0][0]))
    def numeric(result):
        return dict(**identity(result),trajectory=result[0].cpu().tolist(),rotation=result[1].cpu().tolist())
    prepared=[prepare(i) for i in range(0,count,a.stride)]
    def canonical(i):return prepared[i//a.stride]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in (0,a.stride,2*a.stride):
            set_seed(2711+i);sample(data=helper.to_device(canonical(i),'cuda'))
        initial=[(x.keys.cpu().clone(),x.values.cpu().clone()) for x in model._past_key_values.layers]
        def restore():
            for layer,(k,v) in zip(model._past_key_values.layers,initial):
                layer.keys.copy_(k);layer.values.copy_(v)
            torch.cuda.synchronize()
        pos=torch.arange(model.prefill_seq_length,device='cuda')
        pos=pos[~torch.isin(pos,model.streaming_cache_position)]
        def history():return [dict(keys=tensor_identity(x.keys.index_select(2,pos)),
            values=tensor_identity(x.values.index_select(2,pos))) for x in model._past_key_values.layers]
        warm=cache_inventory(cache);save(a.out/'cache_after_warmup.json',warm)
        indices=list(range(3*a.stride,count,a.stride));period=a.stride*100000000;rules=[a.rule]
        summaries=[];interval={'ordinary':1,'fixed':2,'every4':4,'planned':16}.get(a.rule)
        full_references=[]
        for repeat in range(2):
            restore();reference={}
            for i in indices:
                set_seed(2711+i)
                reference[i]=numeric(sample(data=helper.to_device(canonical(i),'cuda')))
            full_references.append(reference)
        self_checks={i:compare_numeric(full_references[1][i],full_references[0][i]) for i in indices}
        save(a.out/'full_references.json',dict(references=full_references,self_checks=self_checks))
        for rule in rules:
            restore();adapter=FlashDrivePhases(model,sample)
            q=queue.Queue(maxsize=1 if rule=='latest' else 2)
            stop=threading.Event();finished=threading.Event();errors=[];dropped=[];preps=[]
            origin=time.monotonic_ns()+50000000
            def producer():
                try:
                    with torch.inference_mode():
                        for j,i in enumerate(indices):
                            delay=(origin+j*period-time.monotonic_ns())/1e9
                            if delay>0 and stop.wait(delay):return
                            if stop.is_set():return
                            t=time.monotonic_ns();data=prepare(i);done=time.monotonic_ns()
                            prep=dict(index=i,source_ns=j*period,prepare_start_ns=t-origin,
                                prepare_end_ns=done-origin,prepare_ns=done-t)
                            preps.append(prep)
                            while not stop.is_set():
                                try:q.put((data,prep),timeout=.01);break
                                except queue.Full:
                                    if rule=='latest':
                                        try:dropped.append(q.get_nowait()[1]['index'])
                                        except queue.Empty:pass
                except BaseException as e:errors.append(repr(e))
                finally:finished.set()
            thread=threading.Thread(target=producer,daemon=True);thread.start()
            rows=[];outputs=[];members=[0,a.stride,2*a.stride]
            try:
                while not finished.is_set() or not q.empty():
                    try:data,prep=q.get(timeout=.1)
                    except queue.Empty:continue
                    i=prep['index'];members=members[-3:]+[i]
                    t=time.monotonic_ns();set_seed(2711+i)
                    device=helper.to_device(data,'cuda');adapter.ingest(device);torch.cuda.synchronize()
                    generate=(q.empty() if rule=='ingest_first' else ((i-3*a.stride)//a.stride)%interval==0)
                    result=adapter.generate() if generate else adapter.discard()
                    if result is not None:
                        xyz,rot,extra=result;xyz,rot=xyz.cpu(),rot.cpu();result=(xyz,rot,extra)
                    torch.cuda.synchronize();done=time.monotonic_ns()
                    rows.append(dict(**prep,model_start_ns=t-origin,publish_ns=done-origin,
                        service_ns=done-t,generated=generate,history_source_indices=members.copy()))
                    if result is not None:
                        ade,_=official.compute_min_ade(data['ego_future_xyz'],xyz)
                        outputs.append(dict(index=i,minADE_m=ade,trajectory=xyz.tolist(),rotation=rot.tolist(),
                            truth=data['ego_future_xyz'].tolist(),**identity(result)))
                thread.join(timeout=2);assert not thread.is_alive() and not errors,errors
            finally:
                stop.set();thread.join(timeout=2)
                model._dflash_generate=adapter.original_generate;model._dflash_prefill=adapter.original_prefill
            final_history=history()
            # Replay exactly the accepted source sequence, generating each result.
            restore();reference={}
            for row in rows:
                i=row['index'];set_seed(2711+i)
                reference[i]=numeric(sample(data=helper.to_device(canonical(i),'cuda')))
            bad=[o['index'] for o in outputs if any(o[k]!=reference[o['index']][k] for k in ('xyz','rot','cot'))]
            same_history=history()==final_history
            replay_checks={o['index']:compare_numeric(o,reference[o['index']]) for o in outputs}
            full_checks={o['index']:compare_numeric(o,full_references[0][o['index']]) for o in outputs}
            summary=dict(rule=rule,stride=a.stride,period_ms=period/1e6,offered=len(indices),accepted=len(rows),outputs=len(outputs),dropped=dropped,
                differing_indices=bad,history_exact=same_history,equivalence_pass=not bad and same_history,
                numeric_pass=same_history and all(c['pass'] for c in replay_checks.values()),
                drain_ms=rows[-1]['publish_ns']/1e6,observation_ms=len(indices)*period/1e6,
                final_start_age_ms=(rows[-1]['model_start_ns']-rows[-1]['source_ns'])/1e6,
                budgets={str(b):dict(all=coverage(rows,period,len(indices),b*1000000),
                    after_1s=coverage(rows,period,len(indices),b*1000000,1000000000)) for b in (400,500,1000)},
                mean_minADE_m=sum(o['minADE_m'] for o in outputs)/len(outputs) if outputs else None)
            save(a.out/(rule+'.json'),dict(rows=rows,outputs=outputs,preparations=preps,summary=summary,
                reference=reference,final_history=final_history,replay_checks=replay_checks,full_checks=full_checks))
            summaries.append(summary);save(a.out/'summaries.json',summaries)
            print('FLOW',rule,json.dumps(summary),flush=True)
        after=cache_inventory(cache);save(a.out/'cache_after.json',after)
        changed=[k for k in warm.keys()&after.keys() if launch_config(warm[k])!=launch_config(after[k])]
        record=dict(threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),raw_sha256=meta['sha256'],order=rules,worker_sha256=sha(__file__),
            wall_ns=time.monotonic_ns()-begin,changed_launches=changed,added_launches=sorted(after.keys()-warm.keys()),
            completed=all(s['history_exact'] for s in summaries) and not changed and warm.keys()==after.keys(),
            numeric_pass=all(s['numeric_pass'] for s in summaries),self_numeric_pass=all(c['pass'] for c in self_checks.values()),
            scope='P2 fresh-period decoded-sensor service including online preparation and same-history replay',
            stride=a.stride,period_ms=period/1e6)
        save(a.out/'complete.json',record)
        assert record['completed'],'Stream equivalence or identity failed; retained, no dependent repeats'


if __name__=='__main__':main()
