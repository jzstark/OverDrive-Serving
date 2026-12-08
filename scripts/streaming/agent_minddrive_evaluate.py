"""External MindDrive pilot evaluator: continuous history within each sequence."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import time
import cv2
import numpy as np
import torch


def digest(value):
    if torch.is_tensor(value):
        v=value.detach().cpu().contiguous()
        return dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    if isinstance(value,np.ndarray):
        return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value,dict):return {str(k):digest(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [digest(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def memory(model):
    return {name:{k:copy.deepcopy(v) for k,v in vars(head).items()
                  if 'memory' in k or k in ('sample_time','his_state_counter','planning_memory')}
            for name,head in [('map',model.map_head),('object',model.pts_bbox_head),('model',model)]}


def restore_memory(model, snapshot):
    for name,head in [('map',model.map_head),('object',model.pts_bbox_head),('model',model)]:
        for k in list(vars(head)):
            if ('memory' in k or k in ('sample_time','his_state_counter','planning_memory')) and k not in snapshot[name]:
                delattr(head,k)
        for k,v in snapshot[name].items():setattr(head,k,copy.deepcopy(v))


def restore_rng(s):
    torch.set_rng_state(s['rng']['cpu']);torch.cuda.set_rng_state(s['rng']['cuda'])
    n=s['numpy_rng'];np.random.set_state((n[0],n[1].numpy().astype(np.uint32),*n[2:]))
    random.setstate(s['python_rng'])


def rng():
    n=np.random.get_state()
    return digest(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
        numpy=(n[0],n[1],*n[2:]),python=random.getstate()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--program',required=True);p.add_argument('--requests',required=True);p.add_argument('--out',required=True);p.add_argument('--profile',action='store_true');a=p.parse_args()
    manifest=json.loads(Path(a.requests).read_text());c=manifest['context'];root=Path('/inputs')
    torch.set_num_threads(c['threads']);torch.set_num_interop_threads(c['interop_threads'])
    torch.backends.cuda.matmul.allow_tf32=c['identity']['matmul_tf32'];torch.backends.cudnn.allow_tf32=c['identity']['cudnn_tf32']
    torch.backends.cudnn.benchmark=c['cudnn_benchmark'];torch.backends.cudnn.deterministic=c['cudnn_deterministic']
    torch.use_deterministic_algorithms(c['deterministic_algorithms'])
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    from mmcv import Config
    from mmcv.models import build_model
    from mmcv.utils import load_checkpoint
    from mmcv.datasets.pipelines import Compose
    from team_code import minddrive_b2d_agent as upstream
    upstream.SAVE_PATH=None
    cfg=Config.fromfile('/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py')
    start=time.monotonic()
    model=build_model(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model,'/opt/MindDrive/ckpts/minddrive_rltrain.pth',map_location='cpu');model.cuda().eval()
    model.save_path='/out/model_text/'
    pipeline=Compose([v for v in cfg.inference_only_pipeline if v['type']!='LoadMultiViewImageFromFilesInCeph'])
    agent=object.__new__(upstream.MinddriveAgent);agent.model=model;agent.inference_only_pipeline=pipeline
    agent.initialized=True;agent.get_metric_info=lambda:{}
    initial=torch.load(root/'initial.pt',weights_only=False)
    cv2.setNumThreads(initial['opencv_threads'])
    initial_memory=memory(model)
    def reset():
        restore_memory(model,initial_memory)
        for k,v in initial.items():
            if k not in ('planner','opencv_threads'):setattr(agent,k,copy.deepcopy(v))
        s=initial['planner'];agent._route_planner=upstream.RoutePlanner(s['min_distance'],s['max_distance'],lat_ref=s['lat_ref'],lon_ref=s['lon_ref'])
        agent._route_planner.route=copy.deepcopy(s['route']);agent.metric_info={}
    reset();load_s=time.monotonic()-start
    spec=importlib.util.spec_from_file_location('candidate',a.program);program=importlib.util.module_from_spec(spec);spec.loader.exec_module(program)
    context=dict(agent=agent,model=model,pipeline=pipeline)
    start=time.monotonic();program.setup(context);torch.cuda.synchronize();setup_s=time.monotonic()-start
    seen=[]
    def observe(module,args,value):seen.append(value)
    model.register_forward_hook(observe)
    profile=None
    if a.profile:
        from agent_phase_profile import PhaseProfile
        profile=PhaseProfile()
        profile.wrap(type(pipeline),'__call__','pipeline_preparation',cuda=False)
        profile.wrap(model,'forward','model')
        profile.wrap(model.img_backbone,'forward','vision_backbone')
    records=[]
    with torch.inference_mode(c['inference_mode']),torch.set_grad_enabled(c['grad_enabled']):
        for repeat in ([-1,0,1,-2] if a.profile else [-1,0,1]):
            if profile:profile.enabled=repeat==-2
            reset()
            for row in manifest['frames']:
                frame=torch.load(root/row['path'],weights_only=False);restore_rng(frame['rng'])
                for key,value in frame['generators'].items():
                    i,name=key.split(':',1);getattr(pipeline.transforms[int(i)],name).bit_generator.state=copy.deepcopy(value)
                request=dict(input_data=copy.deepcopy(frame['input_data']),timestamp=row['timestamp']);seen.clear()
                before=rng();torch.cuda.synchronize();start=time.monotonic_ns()
                control=program.run(context,request);torch.cuda.synchronize();wall_ms=(time.monotonic_ns()-start)/1e6
                if len(seen)!=1:raise ValueError('expected one model result per frame')
                value=seen[0][0]['pts_bbox']
                record=dict(repeat=repeat,sample_id=row['id'],wall_ms=wall_ms,
                    outputs=digest({k:value[k] for k in ('ego_fut_preds','pw_ego_fut_pred','speed_value','path_value') if k in value}),
                    control=[float(control.steer),float(control.throttle),float(control.brake)],
                    model_history=digest(memory(model)),rng_before=before,rng_after=rng(),
                    pid=dict(turn=list(agent.pidcontroller.turn_controller._window),speed=list(agent.pidcontroller.speed_controller._window)),
                    route=digest(list(agent._route_planner.route)))
                records.append(record)
                Path(a.out).write_text(json.dumps(dict(records=records,load_s=load_s,setup_s=setup_s,
                    contract_fields=['outputs','control','model_history','rng_before','rng_after','pid','route']),indent=2))
                print('FRAME',repeat,row['id'],wall_ms,flush=True)
    if profile:
        data=json.loads(Path(a.out).read_text());data['phase_costs']=profile.result()
        data['phase_costs']['frames']=len(manifest['frames'])
        data['phase_costs']['request_wall_ms']=sum(r['wall_ms'] for r in records if r['repeat']==-2)
        Path(a.out).write_text(json.dumps(data,indent=2))


if __name__=='__main__':main()
