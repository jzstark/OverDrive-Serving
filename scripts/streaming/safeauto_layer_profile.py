"""Diagnostic layer events; CUDA synchronization occurs only in request drain."""
import json
import time
from pathlib import Path


class LayerProfile:
    def __init__(self, choices, event_factory, synchronize, clock=time.monotonic_ns):
        self.choices = list(choices)
        self.event_factory = event_factory
        self.synchronize = synchronize
        self.clock = clock
        self.pending = []
        self.rows = []
        self.active = {}
        self.handles = []
        self.global_call = 0
        self.request_index = -1

    def begin_request(self, phase, repeat, sample_id):
        assert not self.pending and not self.active
        self.request_index += 1
        self.context = dict(request_index=self.request_index, request_phase=phase,
                            repeat=repeat, sample_id=str(sample_id))

    def begin_question(self, question_index):
        self.context['question_index'] = question_index
        self.question_call = 0

    def wrap_forward(self, forward):
        def wrapped(*args, **kwargs):
            past = kwargs.get('past_key_values')
            cached_tokens = int(past[0][0].shape[-2]) if past is not None else 0
            # First call of generate is prefill, including a reused prefix.
            self.call_context = dict(self.context, decoder_call=self.global_call,
                question_decoder_call=self.question_call,
                stage='prefill' if self.question_call == 0 else 'decode',
                generation_token_index=self.question_call, cached_tokens=cached_tokens)
            self.global_call += 1
            self.question_call += 1
            return forward(*args, **kwargs)
        return wrapped

    def before(self, layer_index, hidden):
        assert layer_index not in self.active
        shape = list(hidden.shape)
        event = self.event_factory()
        event.record()
        self.active[layer_index] = (event, self.clock(), dict(self.call_context,
            layer_index=layer_index, hidden_shape=shape, hidden_dtype=str(hidden.dtype),
            token_position_start=self.call_context['cached_tokens'],
            token_position_end_exclusive=self.call_context['cached_tokens']+shape[-2],
            precision=self.choices[layer_index],
            previous_precision=self.choices[layer_index-1] if layer_index else None,
            next_precision=self.choices[layer_index+1] if layer_index+1<len(self.choices) else None))

    def after(self, layer_index):
        stop = self.clock()
        event = self.event_factory()
        event.record()
        start_event, start, row = self.active.pop(layer_index)
        row['host_enqueue_ms'] = (stop-start)/1e6
        self.pending.append((start_event, event, row))

    def attach(self, layers):
        assert len(layers) == len(self.choices)
        for index, layer in enumerate(layers):
            def before(module, args, index=index):
                self.before(index, args[0])
            def after(module, args, output, index=index):
                self.after(index)
            self.handles.extend([layer.register_forward_pre_hook(before),
                                 layer.register_forward_hook(after)])

    def drain(self, output):
        assert not self.active
        self.synchronize()
        request_rows = []
        for start, stop, row in self.pending:
            row['cuda_elapsed_ms'] = start.elapsed_time(stop)
            request_rows.append(row)
        # Each decoder call must traverse every layer exactly once.
        calls = {}
        for row in request_rows:
            calls.setdefault(row['decoder_call'], []).append(row['layer_index'])
        assert calls, 'profile saw no decoder calls'
        assert all(indices == list(range(len(self.choices))) for indices in calls.values())
        self.rows.extend(request_rows)
        self.pending.clear()
        payload = dict(schema_version=1, role='diagnostic_only', layer_choices=self.choices,
            timing='CUDA events on current stream; host enqueue interval; drain outside request wall timer',
            token_position='actual decoder cache offset; first generate call is prefill even with prefix reuse',
            selection_latency='Use a separate run without --layer-profile-output for timing decisions',
            rows=self.rows)
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2)+'\n')
