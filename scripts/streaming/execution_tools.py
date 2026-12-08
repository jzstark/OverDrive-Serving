"""Callable execution tools for an adapter-declared region; shared by Agent arms.

The adapter supplies facts, not an optimization choice. Applying a tool never
grants output qualification. The existing submit/evaluator loop remains in charge.
"""
import importlib
import json
from pathlib import Path
import shutil
import hashlib

TOOLS = {
    'nf4_weights': dict(family='precision',requires=['immutable_weights','fp16_linear_region'],
        module='weight_quant_tool',entry='replace_linears',contract='numeric',
        signal='weight traffic dominates decode',parameters={'keep_last':0},
        verification='full request outputs, persistent state and RNG; independent quality gate'),
    'fp4_weights': dict(family='precision',requires=['immutable_weights','fp16_linear_region'],
        module='weight_quant_tool',entry='replace_linears',contract='numeric',
        signal='weight traffic dominates decode; compare format cost and output together',
        parameters={'quant_type':'fp4','keep_last':0},
        verification='full request outputs, persistent state and RNG; independent quality gate'),
    'quant_scale_precompute': dict(family='invariant_hoist',requires=['immutable_weights','legacy_nf4_scales'],
        module='quant_scale_precompute',entry='install',contract='exact_target',
        signal='repeated decoding of constant quantization metadata',parameters={},
        verification='same full configuration before/after; outputs, packed weights and RNG'),
    'static_decode': dict(family='execution',requires=['legacy_llama_decoder','unpadded_batch_one'],
        module='static_decode_graph',entry='StaticDecode',contract='numeric',
        signal='dynamic KV concatenation or graph-incompatible shapes',parameters={'capacity':2048,'graph':False,'valid_length':False},
        verification='poisoned tails, request reset, prefix ownership, full request outputs/state'),
    'graph_decode': dict(family='execution',requires=['legacy_llama_decoder','unpadded_batch_one','capture_validated'],
        module='static_decode_graph',entry='StaticDecode',contract='numeric',
        signal='host launch gaps on decoder critical path',parameters={'capacity':2048,'graph':True,'valid_length':False},
        verification='quantized backend capture gate plus static-decode and full request checks'),
    'layer_l2_prefetch': dict(family='execution',requires=['immutable_weights','ordered_decoder_layers','prefetch_kernel_validated'],
        module='weight_prefetch',entry='LayerPrefetch',contract='exact_target',
        signal='next-layer weight traffic on serial critical path',
        parameters={'ptx':None,'mode':'overlap','max_bytes':0},
        verification='changed inputs, Graph replay, all request outputs/state/RNG; compare against no prefetch'),
}


def eligibility(name, facts):
    tool=TOOLS[name]
    return [fact for fact in tool['requires'] if facts.get(fact) is not True]


def apply(name, region, facts, parameters=None):
    missing=eligibility(name,facts)
    if missing:raise ValueError('missing prerequisite: '+', '.join(missing))
    tool=TOOLS[name];params=dict(tool['parameters'])
    supplied=parameters or {}
    if set(supplied)-set(params):raise ValueError('unknown tool parameter')
    # Separate static/Graph entries keep the capture gate mandatory.
    if 'graph' in supplied and supplied['graph']!=params['graph']:
        raise ValueError('choose the matching execution tool')
    params.update(supplied)
    return getattr(importlib.import_module(tool['module']),tool['entry'])(region,**params)


def export_bundle(destination):
    """Copy the same readable/importable tools into either isolated Agent source."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).parent
    files=['execution_tools.py']+sorted({t['module']+'.py' for t in TOOLS.values()})
    for name in files:shutil.copy2(source/name,destination/name)
    receipt=dict(tools=TOOLS,files={name:hashlib.sha256((destination/name).read_bytes()).hexdigest() for name in files},
        usage='from execution_tools import apply; call during setup on adapter-declared region. StaticDecode returns a forward wrapper. Submit through unchanged evaluator.',
        qualification='unqualified until complete-configuration evaluation; parent numeric contract remains numeric')
    (destination/'tool_catalog.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
