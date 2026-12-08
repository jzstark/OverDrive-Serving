"""Record real decode inputs, then pair their replay with another video's encoder."""
import torch
from sm_partition_pair import cpu,check,run,save


class DecodeFixture:
    def __init__(self,decoder,head):
        self.decoder,self.head=decoder,head
        self.tokens=[];self.expected=[];self.initial=None;self.closed=False

    def __call__(self,**kw):
        ids,past=kw.get('input_ids'),kw.get('past_key_values')
        decode=ids is not None and ids.shape==(1,1) and past is not None
        if not decode and self.tokens:self.closed=True
        record=decode and not self.closed and len(self.tokens)<8
        if record and self.initial is None:self.initial=cpu(past)
        result=self.decoder(**kw)
        if record:
            self.tokens.append(ids.clone())
            self.expected.append(cpu(self.head(result.last_hidden_state)[:,-1].argmax(-1)))
        return result

    def probe(self,vision,pixels,out,bridge,sm_ptx,reverse=False):
        assert self.tokens and self.initial is not None
        d=self.decoder;length=self.initial[0][0].shape[2]
        initial=tuple(tuple(x.to('cuda') for x in layer) for layer in self.initial)
        rng=torch.cuda.get_rng_state().clone()
        def reset():
            for layer,values in zip(d.cache,initial):
                for dst,src in zip(layer,values):
                    dst.zero_();dst[:,:,:length].copy_(src)
            torch.cuda.set_rng_state(rng)
        def decode():
            values=[];d.active=True
            try:
                for i,token in enumerate(self.tokens):
                    d.ids.copy_(token);d.length=length+i+1;d.position.fill_(length+i)
                    d.mask.copy_(torch.where(d.slots<=d.position.view(1,1,1,1),0.,torch.finfo(d.mask.dtype).min))
                    values.append(self.head(d.compute())[:,-1].argmax(-1))
            finally:d.active=False
            return torch.stack(values)
        def state():
            return tuple(tuple(x[:,:,length:length+len(self.tokens)] for x in layer) for layer in d.cache)
        reset();got=cpu(decode());expected=torch.stack(self.expected)
        audit=check(expected,got);assert audit['exact'],audit
        run(decode,lambda:vision(pixels),reset,state,out,bridge,sm_ptx,reverse)
        save(out/'fixture.json',dict(steps=len(self.tokens),prefix_length=length,vision_shape=list(pixels.shape),
             recorded_token_check=audit,scope='actual first-question decode trace; fixed observed token inputs, not live autoregressive service'))
