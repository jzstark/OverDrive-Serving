"""Per-layer precision on the unchanged SafeAuto request worker.

--layer-choices PATH supplies a JSON list of 32 fp16/nf4/fp4 strings.
--layer-profile-output PATH enables a diagnostic run; omit it for timing.
The source patch assertions deliberately fail if the frozen worker changes.
"""
from pathlib import Path


def replace_once(source, anchor, replacement):
    assert source.count(anchor) == 1, 'worker anchor changed: '+repr(anchor)
    return source.replace(anchor, replacement, 1)


def build_source(source):
    source = replace_once(source, "    args = parser.parse_args()\n", '''    parser.add_argument('--layer-choices', type=Path, required=True)
    parser.add_argument('--layer-profile-output', type=Path)
    args = parser.parse_args()
    args.layer_choices = args.layer_choices.resolve()
    if args.layer_profile_output:
        args.layer_profile_output = args.layer_profile_output.resolve()
    layer_choices = json.loads(args.layer_choices.read_text())
    assert isinstance(layer_choices, list) and len(layer_choices) == 32
    assert all(choice in ('fp16', 'nf4', 'fp4') for choice in layer_choices)
    assert not args.weight_quant and not args.quant_keep_last
    assert not args.precompute_quant_scales, 'layer precision experiment keeps scales unchanged'
    assert not args.mlp_probe_library and not args.sm_pair_bridge
    assert not args.profile_request and not args.nsys_request
    assert not args.layer_profile_output or args.decode_execution != 'graph', 'Graph replay bypasses Python layer hooks'
    assert all(choice == 'fp16' for choice in layer_choices) or args.bnb_stream_bridge
''')
    source = replace_once(source, "    if args.weight_quant:\n", '''    from execution_tools import apply
    layers = model.get_model().layers
    assert len(layers) == len(layer_choices)
    layer_receipts = []
    for layer_index, (layer, choice) in enumerate(zip(layers, layer_choices)):
        receipt = dict(layer_index=layer_index, precision=choice)
        if choice != 'fp16':
            region = torch.nn.ModuleList([layer])
            assert region[0] is layers[layer_index]
            receipt['tool'] = apply(choice+'_weights', region,
                dict(immutable_weights=True, fp16_linear_region=True))
            assert len(receipt['tool']['modules']) == 7, 'SafeAuto Llama projection inventory changed'
        layer_receipts.append(receipt)
    save(args.out/'layer_precision.json', dict(schema_version=1,
        layer_choices=layer_choices, choices_sha256=digest(args.layer_choices.read_bytes()),
        worker_source_sha256=layer_worker_source_sha256, wrapper_source_sha256=layer_wrapper_source_sha256,
        profile_role='diagnostic_only' if args.layer_profile_output else 'unprofiled_timing',
        layers=layer_receipts))
    torch.cuda.empty_cache()
    if args.weight_quant:
''')
    source = replace_once(source, "    kv = PrefixKVReuse(decoder_forward, 'prefix_kv' in opts)\n", '''    layer_profiler = None
    if args.layer_profile_output:
        from safeauto_layer_profile import LayerProfile
        layer_profiler = LayerProfile(layer_choices,
            lambda: torch.cuda.Event(enable_timing=True), torch.cuda.synchronize)
        layer_profiler.attach(model.get_model().layers)
        decoder_forward = layer_profiler.wrap_forward(decoder_forward)
    kv = PrefixKVReuse(decoder_forward, 'prefix_kv' in opts)
''')
    source = replace_once(source, "            torch.cuda.synchronize(); start = time.monotonic_ns()\n", '''            if layer_profiler:
                layer_profiler.begin_request(phase, repeat, sid)
            torch.cuda.synchronize(); start = time.monotonic_ns()
''')
    source = replace_once(source, "                part_start = time.monotonic_ns()\n", '''                if layer_profiler:
                    layer_profiler.begin_question(qi)
                part_start = time.monotonic_ns()
''')
    source = replace_once(source, "            after_rng = rng_fingerprint()\n", '''            if layer_profiler:
                layer_profiler.drain(args.layer_profile_output)
            after_rng = rng_fingerprint()
''')
    return source


def main():
    import hashlib
    original = Path(__file__).with_name('safeauto_toolbox_worker.py')
    source = original.read_text()
    namespace = dict(__name__='__main__', __file__=str(original),
        layer_worker_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        layer_wrapper_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    exec(compile(build_source(source), str(original), 'exec'), namespace)


if __name__ == '__main__':
    main()
