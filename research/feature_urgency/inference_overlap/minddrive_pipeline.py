"""Two-frame execution with native stateful tails and bounded vision submission."""
import time

import torch

from experiment_utils import clone, compare, outputs, restore, save, state


def vision_steps(model,img):
    """Native EVA operations with a yield after the prefix and every block."""
    amp=bool(model.fp16_enabled)
    with torch.cuda.amp.autocast(enabled=amp):
        img=img.half() if amp else img
        batch=img.size(0)
        if img.dim()==6:
            img=img.flatten(1,2)
        if img.dim()==5 and img.size(0)==1:
            img.squeeze_()
        elif img.dim()==5:
            b,n,c,h,w=img.shape
            img=img.reshape(b*n,c,h,w)
        if model.use_grid_mask:
            img=model.grid_mask(img)
        backbone=model.img_backbone
        x=backbone.patch_embed(img.to(backbone.patch_embed.proj.weight.dtype))
        if backbone.pos_embed is not None:
            get_abs_pos=backbone.forward.__func__.__globals__['get_abs_pos']
            x=x+get_abs_pos(backbone.pos_embed,backbone.pretrain_use_cls_token,
                            (x.shape[1],x.shape[2])).to(x.dtype)
    yield 'prefix'
    for i,block in enumerate(backbone.blocks):
        with torch.cuda.amp.autocast(enabled=amp):
            x=block(x)
        yield 'block_%d'%i
    with torch.cuda.amp.autocast(enabled=amp):
        features=[x.permute(0,3,1,2)]
        if model.with_img_neck:
            features=model.img_neck(features)
        x=features[model.position_level]
        bn,c,h,w=x.shape
        x=x.view(batch,int(bn/batch),c,h,w)
    return x.float() if amp else x


class PendingVision:
    def __init__(self,model,img,stream):
        self.steps=vision_steps(model,img)
        self.stream=stream
        self.event=None
        self.result=None
        self.submitted=[]

    def advance(self,force=False):
        if self.result is not None:
            return
        if not force and self.event is not None and not self.event.query():
            return
        with torch.cuda.stream(self.stream):
            try:
                label=next(self.steps)
                self.submitted.append(label)
            except StopIteration as e:
                self.result=e.value
            self.event=torch.cuda.Event()
            self.event.record()

    def drain(self):
        while self.result is None:
            self.advance(force=True)
        torch.cuda.current_stream().wait_event(self.event)
        return self.result


def finish(model,metas,data,features):
    original=model.extract_feat
    model.extract_feat=lambda img: features
    try:
        return model.simple_test(metas,**data)
    finally:
        model.extract_feat=original


def pair_run(model,inputs,mode,offset_ms=0):
    (meta0,data0),(meta1,data1)=inputs
    main=torch.cuda.current_stream()
    side=torch.cuda.Stream()
    begin,first,end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    torch.cuda.synchronize()
    wall=time.perf_counter()
    begin.record(main)
    with torch.cuda.nvtx.range('PAIR|'+mode):
        with torch.cuda.nvtx.range('FRAME0|vision'):
            feat0=model.extract_feat(data0['img'])
        ready=torch.cuda.Event()
        ready.record(main)
        ready.synchronize()
        # The first native position inverse already waits for this vision.
        delay=offset_ms/1000-(time.perf_counter()-wall)
        if delay>0:
            time.sleep(delay)
        side.wait_event(ready)
        pending=None
        handles=[]
        feat1=None
        if mode=='module':
            with torch.cuda.stream(side),torch.cuda.nvtx.range('FRAME1|vision'):
                feat1=model.extract_feat(data1['img'])
                next_ready=torch.cuda.Event()
                next_ready.record()
        elif mode=='groups':
            pending=PendingVision(model,data1['img'],side)
            pending.advance()
            def advance(module,args):
                pending.advance()
            for name,module in model.named_modules():
                if ('.transformer.query_decoder._layers.' in name and name.rsplit('.',1)[-1].isdigit()) or (
                    name.startswith('lm_head.base_model.model.model.layers.') and name.rsplit('.',1)[-1].isdigit()):
                    handles.append(module.register_forward_pre_hook(advance))
        with torch.cuda.nvtx.range('FRAME0|tail'):
            result0=finish(model,meta0,data0,feat0)
        for h in handles:
            h.remove()
        first.record(main)
        first.synchronize()
        first_wall=(time.perf_counter()-wall)*1000
        snapshot0=state(model)
        if mode=='serial':
            with torch.cuda.nvtx.range('FRAME1|vision'):
                feat1=model.extract_feat(data1['img'])
        elif mode=='module':
            main.wait_event(next_ready)
        elif mode=='groups':
            feat1=pending.drain()
        with torch.cuda.nvtx.range('FRAME1|tail'):
            result1=finish(model,meta1,data1,feat1)
        end.record(main)
        end.synchronize()
        total_wall=(time.perf_counter()-wall)*1000
    return dict(first_ms=begin.elapsed_time(first),total_ms=begin.elapsed_time(end),
                first_wall_ms=first_wall,total_wall_ms=total_wall,
                second_latency_ms=total_wall-offset_ms,
                groups_submitted=None if pending is None else len(pending.submitted)),result0,result1,snapshot0


def e3(out,model,prepared,refs,histories,trace=False):
    rows=[]
    with torch.inference_mode():
        x=clone(prepared[3][1]['img'])
        native=model.extract_feat(clone(x))
        pending=PendingVision(model,x,torch.cuda.current_stream())
        split=pending.drain()
        check=compare(native,split)
        save(out/'vision_split_check.json',check)
        assert check['exact'],check
        if trace:
            torch.cuda.cudart().cudaProfilerStart()
        for repeat in range(1 if trace else 3):
            modes=['serial','module','groups']
            modes=modes[repeat:]+modes[:repeat]
            for index in ([2] if trace else [2,4,6]):
                for mode in modes:
                    restore(model,histories[index-1])
                    inputs=clone(prepared[index:index+2])
                    row,r0,r1,h0=pair_run(model,inputs,mode)
                    row.update(mode=mode,repeat=repeat,index=index,offset_ms=0,
                               output0=compare(refs[index],outputs(r0)),output1=compare(refs[index+1],outputs(r1)),
                               state0=compare(histories[index],h0),state1=compare(histories[index+1],state(model)))
                    rows.append(row)
                    print('E3',mode,repeat,index,round(row['first_wall_ms'],2),round(row['total_wall_ms'],2),
                          row['output0']['exact'],row['output1']['exact'],row['state1']['exact'],flush=True)
                    save(out/'e3.json',rows)
        if not trace:
            for offset in [50,100]:
                for mode in ['serial','module','groups']:
                    restore(model,histories[1])
                    row,r0,r1,h0=pair_run(model,clone(prepared[2:4]),mode,offset)
                    row.update(mode=mode,repeat=0,index=2,offset_ms=offset,
                               output0=compare(refs[2],outputs(r0)),output1=compare(refs[3],outputs(r1)),
                               state0=compare(histories[2],h0),state1=compare(histories[3],state(model)))
                    rows.append(row)
            save(out/'e3.json',rows)
        else:
            torch.cuda.cudart().cudaProfilerStop()


def run_pipeline(mode,out,runtime,model,prepared,refs,histories):
    if mode in ('pipeline','trace'):
        e3(out,model,prepared,refs,histories,trace=mode=='trace')
    else:
        from minddrive_replay import run_replay
        run_replay(mode,out,runtime,model,prepared,refs,histories)
