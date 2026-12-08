"""Real expert continuation versus next-input visual extraction on disjoint SMs."""
import copy
import inspect
import textwrap
import types
from pathlib import Path
import torch
from experiment_utils import clone,compare,outputs,restore,save
from minddrive_deployment_baseline import full_state
from minddrive_state_capture import restore_rng
from minddrive_service_capture import restore_generators
from sm_partition_pair import run as pair


def run(model,agent,raw,ticks,reset,transforms,image_original,observer,out,reverse=False):
    source=textwrap.dedent(inspect.getsource(model.simple_test_pts))
    marker='    if self.with_lm_head:\n';assert source.count(marker)==1
    source=source.replace(marker,'    yield None\n'+marker)
    namespace=dict(model.simple_test_pts.__func__.__globals__)
    exec(compile(source,'<sm-expert-continuation>','exec'),namespace)
    split=types.MethodType(namespace['simple_test_pts'],model)
    (out/'split_function.py').write_text(source)
    captured=[];original=model.simple_test
    def collect(metas,**data):
        row=dict(metas=clone(metas),data=clone(data),before=clone(full_state(model)))
        value=original(metas,**data)
        row['output']=clone(outputs(value),'cpu');captured.append(row);return value
    model.simple_test=collect;reset()
    with torch.no_grad():
        for i,frame in enumerate(raw[:2]):
            restore_rng(frame['rng'])
            restore_generators([image_original if type(t).__name__=='ImagePreparationRewrite' else t for t in transforms],frame['generators'])
            observer.stamps={}
            agent.run_step(copy.deepcopy(frame['input_data']),ticks[i]['simulation_time_s'])
    model.simple_test=original;assert len(captured)==2
    current=captured[0];next_image=clone(captured[1]['data']['img']);ticket=None
    def prepare():
        nonlocal ticket
        if ticket is not None:ticket.close()
        restore(model,current['before']);restore_rng(current['before'])
        data=clone(current['data']);data['img_feats']=model.extract_feat(data['img'])
        if data['img'].dim()==4:data['img']=data['img'].unsqueeze(0)
        ticket=split(clone(current['metas']),**data);next(ticket)
    def tail():
        try:next(ticket)
        except StopIteration as done:
            boxes,text,lanes,metric=done.value
            d=dict(boxes[0]);d.update(lanes[0]);return outputs([dict(pts_bbox=d)])
        raise AssertionError('unexpected continuation yield')
    def vision():return model.extract_feat(next_image.clone())
    with torch.no_grad():
        prepare();got=tail();torch.cuda.synchronize()
        gate=compare(current['output'],clone(got,'cpu'));save(out/'native_gate.json',gate)
        assert gate['exact']
        # Both callable paths retain Python control and GridMask RNG semantics.
        # The backbone is compiled without automatic CUDA Graphs so all launches
        # follow the current green stream. This is not the old graph replay trick.
        pair(tail,vision,prepare,lambda:full_state(model),out/'sm_pair',
             Path('/sm_assets/green_context_bridge.so'),Path('/sm_assets/sm_membership.ptx'),
             reverse,capture=(False,False))
    save(out/'complete.json',dict(scope='actual expert continuation and next prepared visual input; eager control, compiled backbone without automatic graphs',
        native_output_exact=gate['exact'],reverse=reverse))
