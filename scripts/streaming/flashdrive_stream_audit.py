"""One-frame differential audit; timings from instrumented runs are excluded."""
from flashdrive_candidate_probe import fingerprints,rng_identity,save,tensor_identity


class StreamAudit:
    def __init__(self,model,target,path):
        self.case='warmup';self.index=-1;self.target=target;self.path=path
        self.records={};self.references={}
        def inspect(label,stop):
            values=[(x.keys[:,:,:stop].cpu().clone(),x.values[:,:,:stop].cpu().clone()) for x in model._past_key_values.layers]
            item=dict(stop=stop,rng=rng_identity(),differences=[])
            if self.case=='reference':self.references[label]=values
            else:
                for j,(pair,ref) in enumerate(zip(values,self.references[label])):
                    for field,x,y in zip(('keys','values'),pair,ref):
                        if x.shape!=y.shape:item['differences'].append(dict(layer=j,field=field,shape_mismatch=True));continue
                        positions=(x!=y).any(dim=(0,1,3)).nonzero().flatten().tolist()
                        if positions:item['differences'].append(dict(layer=j,field=field,positions=positions,max_abs=float((x.float()-y.float()).abs().max())))
            self.records[self.case+'_'+label]=item
            return item
        prefill=model._dflash_prefill
        def wrapped_prefill(**kwargs):
            value=prefill(**kwargs)
            if self.index==target:inspect('prefill',model.prefill_seq_length)['result']=fingerprints(value)
            return value
        model._dflash_prefill=wrapped_prefill
        tail=model._sample_actions_and_format
        def wrapped_tail(**kwargs):
            if self.index==target:
                item=inspect('action',int(kwargs['action_start_pos'][0]));item['args']=fingerprints(kwargs)
            value=tail(**kwargs)
            if self.index==target:
                item.update(noise=tensor_identity(model._action_noise),xyz=value[0].cpu().tolist(),rot=value[1].cpu().tolist())
                save(path,self.records)
            return value
        model._sample_actions_and_format=wrapped_tail

    def inputs(self,data):
        if self.index==self.target:
            self.records[self.case+'_inputs']=fingerprints(data)

