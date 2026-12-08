"""Fixed-shape CUDA graphs for a Hugging Face language model, and decode KV on them.

* `capture`        -- warm a callable twice on a stream, then capture it as one graph;
* `LanguageGraphs` -- the language model's forward, one graph per input shape, each checked
                      equal to the native forward when it is built;
* `CachedForward`  -- within a generation, earlier tokens' KV stays in fixed storage and each
                      step runs only the new tokens (one graph per (start, length)).
"""
import torch
from transformers.cache_utils import DynamicCache


def capture(fn, stream):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
        output = fn()
    return dict(graph=graph, output=output)


class LanguageGraphs:
    def __init__(self, model, stream):
        self.native = model.language_model.forward
        self.stream = stream
        self.packs = {}

    def __call__(self, embeddings, attention_mask=None, return_dict=True, position_ids=None):
        # batch 1 without padding: the all-one mask is dropped by FlashAttention, positions are the arange
        assert attention_mask is None or bool(torch.all(attention_mask == 1))
        assert position_ids is None
        key = (tuple(embeddings.shape), str(embeddings.dtype), return_dict)
        if key not in self.packs:
            x = embeddings.clone()
            reference = self.native(embeddings, attention_mask, return_dict, None)
            pack = capture(lambda: self.native(x, None, return_dict, None), self.stream)
            pack['x'] = x
            with torch.cuda.stream(self.stream):
                pack['graph'].replay()
            self.stream.synchronize()
            assert _equal(reference, pack['output']), ('graph differs from the native forward', key)
            self.packs[key] = pack
        pack = self.packs[key]
        pack['x'].copy_(embeddings)
        pack['graph'].replay()
        return pack['output']


def _equal(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return not torch.is_tensor(b) and a == b


class FixedKV(DynamicCache):
    """Fixed backing storage; native FlashAttention sees only the written prefix."""

    def __init__(self, config, capacity, dtype, device):
        super().__init__()
        shape = (1, config.num_key_value_heads, capacity, config.hidden_size // config.num_attention_heads)
        self.key_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.zeros_like(x) for x in self.key_cache]
        self.start, self.capacity = 0, capacity

    def get_seq_length(self, layer_idx=0):
        return self.start

    def update(self, key, value, layer_idx, cache_kwargs=None):
        end = self.start + key.shape[2]
        assert end <= self.capacity
        k, v = self.key_cache[layer_idx], self.value_cache[layer_idx]
        k[:, :, self.start:end].copy_(key)
        v[:, :, self.start:end].copy_(value)
        return k[:, :, :end], v[:, :, :end]


class CachedForward:
    """Language forward with KV kept within a generation; calls after it go to `native`.

    The caller calls `reset()` before a generation and sets `generation = False`
    after it, so the action pass that follows runs on the full input.
    """

    def __init__(self, llm, capacity=768):
        self.llm, self.native = llm, llm.forward
        self.fixed = FixedKV(llm.model.config, capacity, llm.model.dtype, 'cuda')
        self.graphs = {}
        self.reset()

    def reset(self):
        self.seen, self.generation = 0, True

    def __call__(self, embeddings, attention_mask=None, return_dict=True, position_ids=None):
        if not self.generation:
            return self.native(embeddings, attention_mask, return_dict, position_ids)
        end = embeddings.shape[1]
        x = embeddings[:, self.seen:]
        assert x.shape[1] > 0
        pos = torch.arange(self.seen, end, device=x.device)
        self.fixed.start = self.seen
        key = (self.seen, x.shape[1])
        if key not in self.graphs:
            sx, sp = x.clone(), pos.clone()

            def run():
                y = self.llm.model(inputs_embeds=sx, past_key_values=self.fixed, use_cache=True, cache_position=sp,
                                   position_ids=sp.unsqueeze(0), attention_mask=None, output_hidden_states=True,
                                   return_dict=True)
                return y.hidden_states[-1], y.logits
            stream = torch.cuda.Stream()
            pack = capture(run, stream)
            stream.synchronize()
            self.graphs[key] = (pack['graph'], sx, sp, pack['output'])
        graph, sx, sp, output = self.graphs[key]
        sx.copy_(x)
        sp.copy_(pos)
        graph.replay()
        self.seen = end
        return output
