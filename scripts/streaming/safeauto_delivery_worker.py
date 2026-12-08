"""Unprofiled delivery path: mixed decoder layers, scales, static decode and Graph."""
import hashlib
from pathlib import Path
from safeauto_layer_precision_worker import build_source as layer_source, replace_once


def scale_receipt(layers, choices, install):
    info = install(layers)
    expected = 7 * sum(choice != 'fp16' for choice in choices)
    assert len(info['modules']) == expected, 'quantized projection inventory changed'
    return dict(info, expected_quantized_modules=expected,
                skipped_fp16_layers=[i for i, p in enumerate(choices) if p == 'fp16'],
                noop=expected == 0, layer_choices=choices)


def build_source(source):
    source = layer_source(source)
    source = replace_once(source,
        "    assert not args.precompute_quant_scales, 'layer precision experiment keeps scales unchanged'\n",
        "    assert not args.layer_profile_output, 'delivery timing forbids profiling hooks'\n")
    start = source.index('    if args.precompute_quant_scales:\n')
    end = source.index('    if args.prefetch_ptx:\n', start)
    source = replace_once(source, source[start:end], '''    save(args.out/'delivery_identity.json', dict(schema_version=1,
        source_sha256=delivery_sources, layer_choices=layer_choices,
        precompute_quant_scales=args.precompute_quant_scales,
        execution=args.decode_execution or 'eager', valid_length=args.decode_valid_length,
        profile_hooks=False, warm_all=args.warm_all))
    if args.precompute_quant_scales:
        from quant_scale_precompute import install
        info=delivery_scale_receipt(model.get_model().layers,layer_choices,install)
        save(args.out/'quant_scale_precompute.json',info)
''')
    return source


def main():
    base = Path(__file__).parent
    files = ['safeauto_delivery_worker.py','safeauto_layer_precision_worker.py',
             'safeauto_toolbox_worker.py','quant_scale_precompute.py','static_decode_graph.py',
             'execution_tools.py','weight_quant_tool.py','bnb_stream_bridge.py']
    hashes = {name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in files}
    original = base/'safeauto_toolbox_worker.py'
    namespace = dict(__name__='__main__', __file__=str(original),
        layer_worker_source_sha256=hashes[original.name],
        layer_wrapper_source_sha256=hashes['safeauto_layer_precision_worker.py'],
        delivery_sources=hashes, delivery_scale_receipt=scale_receipt)
    exec(compile(build_source(original.read_text()), str(original), 'exec'), namespace)


if __name__ == '__main__':
    main()
