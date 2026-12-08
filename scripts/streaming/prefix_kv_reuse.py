"""Request-scoped, exact-input-prefix reuse for a causal decoder prefill.

Inputs are expanded embeddings (including visual tokens). This preserves the
mathematical prefix but changing GEMM shapes may change floating point outputs.
The adapter must assert deterministic eval, default positions and no padding.
"""
import time


def common_prefix_rows(left, right):
    import torch
    n=min(left.shape[1],right.shape[1]-1)
    if n<=0:return 0
    same=(left[:,:n]==right[:,:n]).all(dim=-1).squeeze(0)
    different=torch.nonzero(~same,as_tuple=False)
    return int(different[0,0].item()) if different.numel() else n


def trim_kv(past, length):
    return tuple(tuple(t[:,:,:length,:] for t in layer) for layer in past)


class PrefixKVReuse:
    def __init__(self, forward, enabled, cuda_events=True):
        self.forward=forward
        self.enabled=enabled
        self.cuda_events=cuda_events
        self.begin()

    def begin(self):
        self.embeds=None
        self.past=None
        self.calls=[]

    def __call__(self, *args, **kwargs):
        import torch
        assert not args, 'adapter requires named decoder arguments'
        embeds=kwargs.get('inputs_embeds')
        prefill=kwargs.get('past_key_values') is None and embeds is not None
        length=embeds.shape[1] if prefill else 1
        reused=0
        before=time.monotonic_ns()
        if prefill and self.enabled:
            assert embeds.shape[0]==1 and kwargs.get('input_ids') is None
            assert kwargs.get('position_ids') is None
            assert kwargs.get('use_cache') and kwargs.get('return_dict')
            assert not kwargs.get('output_hidden_states') and not kwargs.get('output_attentions')
            mask=kwargs.get('attention_mask')
            assert mask is None or (mask.shape==(1,length) and bool(torch.all(mask==1)))
            if self.embeds is not None:
                reused=common_prefix_rows(self.embeds,embeds)
                if reused:
                    kwargs=dict(kwargs,inputs_embeds=embeds[:,reused:],
                                past_key_values=trim_kv(self.past,reused))
        events=None
        if self.cuda_events:
            events=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
            events[0].record()
        out=self.forward(**kwargs)
        if events:events[1].record()
        if prefill and self.enabled:
            self.embeds=embeds.detach()
            self.past=out.past_key_values
            assert self.past[0][0].shape[-2]==length
        self.calls.append(dict(prefill=prefill,length=length,reused=reused,events=events,
                               host_ms=(time.monotonic_ns()-before)/1e6))
        return out

    def statistics(self, start=0):
        rows=self.calls[start:]
        return dict(prefills=[dict(length=r['length'],reused=r['reused'],
                    gpu_ms=r['events'][0].elapsed_time(r['events'][1]) if r['events'] else None)
                    for r in rows if r['prefill']],
                    decode_calls=sum(not r['prefill'] for r in rows),
                    decode_gpu_ms=sum(r['events'][0].elapsed_time(r['events'][1])
                        for r in rows if not r['prefill'] and r['events']))
