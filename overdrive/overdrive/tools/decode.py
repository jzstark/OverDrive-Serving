"""Decode-side rewrites of a legacy Llama decoder: static KV and graphs, prefix KV, scoped memo."""
import math
import types

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


class StaticDecode:
    """Decoder-body forward with request-local static KV for single-token decode steps.

    Prefill stays upstream; decode copies the prefill cache into fixed storage and
    returns views of the valid slots. With `graph`, each decode length is captured
    once and replayed. The LM head, sampling and EOS handling stay in the caller.
    """

    def __init__(self, body, graph=False, capacity=2048, valid_length=False):
        self.body, self.original = body, body.forward
        self.graph_mode, self.capacity, self.valid_length = graph, capacity, valid_length
        self.active = False
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle() if graph else None
        weight = body.embed_tokens.weight
        self.ids = torch.zeros((1, 1), device=weight.device, dtype=torch.long)
        self.position = torch.zeros((1, 1), device=weight.device, dtype=torch.long)
        self.slots = torch.arange(capacity, device=weight.device).view(1, 1, 1, -1)
        self.mask = torch.zeros((1, 1, 1, capacity), device=weight.device, dtype=weight.dtype)
        self.cache = []
        for index, layer in enumerate(body.layers):
            a = layer.self_attn
            assert a.pretraining_tp == 1
            shape = (1, a.num_key_value_heads, capacity, a.head_dim)
            self.cache.append(tuple(torch.zeros(shape, device=weight.device, dtype=weight.dtype) for _ in range(2)))
            a.rotary_emb(self.cache[-1][1], seq_len=capacity)
            a.forward = types.MethodType(self._attention(a.forward, index), a)

    def _attention(self, original, index):
        def attention(module, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                      output_attentions=False, use_cache=False):
            if not self.active:
                return original(hidden_states, attention_mask, position_ids, past_key_value, output_attentions,
                                use_cache)
            q = module.q_proj(hidden_states).view(1, 1, module.num_heads, module.head_dim).transpose(1, 2)
            k = module.k_proj(hidden_states).view(1, 1, module.num_key_value_heads, module.head_dim).transpose(1, 2)
            v = module.v_proj(hidden_states).view(1, 1, module.num_key_value_heads, module.head_dim).transpose(1, 2)
            cos, sin = module.rotary_emb(v, seq_len=self.capacity)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, self.position)
            kc, vc = self.cache[index]
            kc.index_copy_(2, self.position.view(-1), k)
            vc.index_copy_(2, self.position.view(-1), v)
            mask = self.mask
            if self.valid_length:
                kc = kc[:, :, :self.length].contiguous()
                vc = vc[:, :, :self.length].contiguous()
                mask = mask[:, :, :, :self.length].contiguous()
            scores = torch.matmul(q, repeat_kv(kc, module.num_key_value_groups).transpose(2, 3)) / math.sqrt(
                module.head_dim)
            probs = torch.softmax(scores + mask, dim=-1, dtype=torch.float32).to(q.dtype)
            result = torch.matmul(probs, repeat_kv(vc, module.num_key_value_groups)).transpose(1, 2).contiguous()
            return module.o_proj(result.reshape(1, 1, module.hidden_size)), None, None
        return attention

    def compute(self):
        hidden = self.body.embed_tokens(self.ids)
        for layer in self.body.layers:
            hidden = layer(hidden, attention_mask=self.mask, position_ids=self.position, output_attentions=False,
                           use_cache=False)[0]
        return self.body.norm(hidden)

    def __call__(self, *args, **kwargs):
        assert not args
        past, ids = kwargs.get('past_key_values'), kwargs.get('input_ids')
        if ids is None or ids.shape != (1, 1) or past is None:
            return self.original(**kwargs)
        length = past[0][0].shape[2]
        if length >= self.capacity:
            return self.original(**kwargs)
        assert not kwargs.get('output_attentions') and not kwargs.get('output_hidden_states')
        assert kwargs.get('return_dict') and kwargs.get('use_cache')
        if past[0][0].data_ptr() != self.cache[0][0].data_ptr():
            for old, new in zip(past, self.cache):
                for source, target in zip(old, new):
                    target.zero_()
                    target[:, :, :length].copy_(source)
        self.ids.copy_(ids)
        self.length = length + 1
        self.position.fill_(length)
        self.mask.copy_(torch.where(self.slots <= self.position.view(1, 1, 1, 1), 0.,
                                    torch.finfo(self.mask.dtype).min))
        self.active = True
        try:
            key = self.length if self.valid_length else 0
            graph, output = self.graphs.get(key, (None, None))
            if self.graph_mode and graph is None:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.compute()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool):
                    output = self.compute()
                self.graphs[key] = (graph, output)
            if self.graph_mode:
                graph.replay()
                hidden = output
            else:
                hidden = self.compute()
        finally:
            self.active = False
        valid = tuple(tuple(t[:, :, :length + 1] for t in layer) for layer in self.cache)
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=valid)


class PrefixKVReuse:
    """Within a request, reuse the KV of the longest matching prefix of the input embeddings.

    The caller asserts deterministic eval, default positions and no padding; a
    shorter prefill changes GEMM shapes, so the contract is numeric.
    """

    def __init__(self, forward, enabled):
        self.forward, self.enabled = forward, enabled
        self.begin()

    def begin(self):
        self.embeds = self.past = None

    def __call__(self, *args, **kwargs):
        assert not args, 'named decoder arguments'
        embeds = kwargs.get('inputs_embeds')
        prefill = kwargs.get('past_key_values') is None and embeds is not None
        if prefill and self.enabled:
            length = embeds.shape[1]
            assert embeds.shape[0] == 1 and kwargs.get('input_ids') is None and kwargs.get('position_ids') is None
            assert kwargs.get('use_cache') and kwargs.get('return_dict')
            assert not kwargs.get('output_hidden_states') and not kwargs.get('output_attentions')
            mask = kwargs.get('attention_mask')
            assert mask is None or (mask.shape == (1, length) and bool(torch.all(mask == 1)))
            reused = _common_prefix(self.embeds, embeds) if self.embeds is not None else 0
            if reused:
                kwargs = dict(kwargs, inputs_embeds=embeds[:, reused:], past_key_values=tuple(
                    tuple(t[:, :, :reused, :] for t in layer) for layer in self.past))
        out = self.forward(**kwargs)
        if prefill and self.enabled:
            self.embeds, self.past = embeds.detach(), out.past_key_values
            assert self.past[0][0].shape[-2] == length
        return out


def _common_prefix(left, right):
    n = min(left.shape[1], right.shape[1] - 1)
    if n <= 0:
        return 0
    same = (left[:, :n] == right[:, :n]).all(dim=-1).squeeze(0)
    different = torch.nonzero(~same, as_tuple=False)
    return int(different[0, 0].item()) if different.numel() else n


class ScopedMemo:
    """Cache a declared pure computation; emptied at the start of every request."""

    def __init__(self):
        self.values = {}

    def begin(self):
        self.values.clear()

    def get(self, key, compute):
        if key not in self.values:
            self.values[key] = compute()
        return self.values[key]
