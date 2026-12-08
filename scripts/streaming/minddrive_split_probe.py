"""Real generator continuation at the perception/expert boundary; all frames ingest."""
import copy,inspect,textwrap,time,types
import torch
from experiment_utils import clone,compare,outputs,restore,save
from minddrive_deployment_baseline import full_state
from minddrive_state_capture import restore_rng
from minddrive_service_capture import restore_generators


def run(model,agent,raw,ticks,reset,transforms,image_original,observer,out):
    original=model.simple_test_pts
    source=textwrap.dedent(inspect.getsource(original))
    marker='    if self.with_lm_head:\n'
    assert source.count(marker)==1
    source=source.replace(marker,'    yield None  # immutable local activation ticket\n'+marker)
    namespace=dict(original.__func__.__globals__)
    exec(compile(source,'<split-at-expert-boundary>','exec'),namespace)
    split=types.MethodType(namespace['simple_test_pts'],model)
    (out/'split_function.py').write_text(source)
    captured=[];simple=model.simple_test
    def capture(metas,**data):
        record=dict(metas=clone(metas),data=clone(data),before=clone(full_state(model)))
        value=simple(metas,**data)
        record.update(output=clone(outputs(value),'cpu'),after=clone(full_state(model)))
        captured.append(record)
        return value
    model.simple_test=capture
    reset()
    with torch.no_grad():
        for i,frame in enumerate(raw):
            restore_rng(frame['rng'])
            originals=[image_original if type(t).__name__=='ImagePreparationRewrite' else t for t in transforms]
            restore_generators(originals,frame['generators'])
            observer.stamps={}
            agent.run_step(copy.deepcopy(frame['input_data']),ticks[i]['simulation_time_s'])
    model.simple_test=simple
    assert len(captured)==len(raw)
    def result(value):
        boxes,text,lanes,metric=value
        d=dict(boxes[0]);d.update(lanes[0])
        return outputs([dict(pts_bbox=d)])
    def ingest(record):
        data=clone(record['data']);metas=clone(record['metas'])
        data['img_feats']=model.extract_feat(data['img'])
        if data['img'].dim()==4:data['img']=data['img'].unsqueeze(0)
        generator=split(metas,**data);next(generator);return generator
    def finish(generator):
        try:next(generator)
        except StopIteration as done:return done.value
        raise AssertionError('more than one split boundary')
    rows=[]
    with torch.no_grad():
        for interval in (1,2,3):
            restore(model,captured[0]['before'])
            for i,record in enumerate(captured):
                restore_rng(record['before']);torch.compiler.cudagraph_mark_step_begin();torch.cuda.synchronize()
                t=time.monotonic();ticket=ingest(record);torch.cuda.synchronize();front=time.monotonic()-t
                state_before_generate=clone(full_state(model))
                generate=i%interval==0 or i==len(captured)-1
                if generate:
                    t=time.monotonic();got=result(finish(ticket));torch.cuda.synchronize();back=time.monotonic()-t
                    ck=compare(record['output'],clone(got,'cpu'))
                else:ticket.close();back=0;ck=None
                after=clone(full_state(model))
                rows.append(dict(interval=interval,index=i,generated=generate,ingest_ms=front*1000,generation_ms=back*1000,
                    output=ck,history_vs_full=compare(record['after'],after),
                    generation_state_change=compare(state_before_generate,after)))
                save(out/'split_results.json',rows)
    save(out/'split_identity.json',dict(frames=len(raw),intervals=[1,2,3],planning_memory=hasattr(model,'planning_memory'),
        scope='actual perception+memory every captured frame; expert continuation every m frames; prepared-input replay, no real-time queue or closed-loop claim'))
    # Hold actual continuations while later frames advance perception history.
    # A serial version lease restores its own state/RNG, then restores the latest
    # live version. No concurrent writes and no SDK state-contract extension.
    assert not hasattr(model,'planning_memory'), 'planning writes require a commit policy'
    tickets=[];lease_rows=[]
    with torch.no_grad():
        restore(model,captured[0]['before']);restore_rng(captured[0]['before'])
        for i,record in enumerate(captured):
            restore_rng(record['before']);torch.compiler.cudagraph_mark_step_begin()
            ticket=ingest(record);torch.cuda.synchronize()
            begin=time.monotonic();version=clone(full_state(model));torch.cuda.synchronize()
            tickets.append((i,ticket,version,(time.monotonic()-begin)*1000))
        live=clone(full_state(model))
        # Out-of-order leases stress ownership after all six ingests have run.
        for j in (0,4,2,5,1,3):
            i,ticket,version,snapshot_ms=tickets[j]
            begin=time.monotonic();restore(model,version);restore_rng(version);torch.cuda.synchronize()
            acquire_ms=(time.monotonic()-begin)*1000
            got=clone(result(finish(ticket)),'cpu');torch.cuda.synchronize()
            output_check=compare(captured[i]['output'],got)
            generated_state=clone(full_state(model))
            begin=time.monotonic();restore(model,live);restore_rng(live);torch.cuda.synchronize()
            release_ms=(time.monotonic()-begin)*1000
            restored=compare(live,full_state(model))
            lease_rows.append(dict(index=i,after_ingests=len(captured),output=output_check,
                live_state_restored=restored,snapshot_ms=snapshot_ms,acquire_ms=acquire_ms,release_ms=release_ms,
                generated_history_vs_native=compare(captured[i]['after'],generated_state)))
            save(out/'lease_results.json',lease_rows)
            assert output_check['exact'] and restored['exact'], 'deferred lease changed output or live state'
