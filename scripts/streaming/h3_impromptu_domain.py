"""CPU declaration/binding for H3's conditional HF-native and vLLM families.

Integer bounds are common experiment bounds, not deductions that larger values
are invalid. Binding is source-backed; the GPU pilot tests backend execution.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

MAX_SPEC=256
MAX_LOOKUP=4096
VLLM_KEYS=('precision','template','mode','spec_tokens','lookup_min','lookup_max')


def declaration():
    return dict(families={
        'hf_native':{},
        'vllm':dict(precision=['bf16','fp8'],template=[False,True],mode=['native','ngram'],
            spec_tokens=dict(min=1,max=MAX_SPEC),lookup_min=dict(min=1,max=MAX_LOOKUP),
            lookup_max=dict(min=1,max=MAX_LOOKUP))},
        bounds_origin=dict(spec_tokens='operational bound: existing output horizon 256; not a vLLM validity proof',
            lookup='operational bound: existing max_model_len 4096; larger values not declared invalid'),
        native_conditions=['positive speculative length; 0 < lookup_min <= lookup_max (runner assertion, all modes)'],
        semantic_exclusions=[],
        normalization=['native mode does not pass speculative_config; reset inactive spec/lookup to runner defaults'],
        fixed_engine=dict(max_model_len=4096,max_num_seqs=1,enforce_eager=False,enable_prefix_caching=True),
        unbound=['arbitrary HF optimizations','vLLM graph/cache scheduling switches','SM partition family','full raw input-to-publish scheduling'])


def counts():
    raw=1+8*MAX_SPEC*MAX_LOOKUP**2
    valid=1+8*MAX_SPEC*(MAX_LOOKUP*(MAX_LOOKUP+1)//2)
    unique=1+4+4*MAX_SPEC*(MAX_LOOKUP*(MAX_LOOKUP+1)//2)
    return dict(raw_declared=raw,after_native=valid,after_semantic=valid,after_inactive_aliases=unique,
        native_rejected=raw-valid,semantic_rejected=0,inactive_aliases=valid-unique)


def validate(candidate):
    if set(candidate)!= {'family','parameters'}:raise ValueError('candidate fields')
    family=candidate['family'];p=candidate['parameters']
    if family=='hf_native':
        if p:raise ValueError('HF native has no vLLM parameters')
        return
    if family!='vllm' or set(p)!=set(VLLM_KEYS):raise ValueError('unknown conditional family/fields')
    if p['precision'] not in ('bf16','fp8') or type(p['template']) is not bool or p['mode'] not in ('native','ngram'):
        raise ValueError('categorical value outside declaration')
    for key,upper in [('spec_tokens',MAX_SPEC),('lookup_min',MAX_LOOKUP),('lookup_max',MAX_LOOKUP)]:
        if type(p[key]) is not int or not 1<=p[key]<=upper:raise ValueError('outside common operational integer bounds: '+key)


def native_failure(candidate):
    validate(candidate)
    p=candidate['parameters']
    return 'runner_lookup_min_exceeds_max' if candidate['family']=='vllm' and p['lookup_min']>p['lookup_max'] else None


def normalize(candidate):
    reason=native_failure(candidate)
    if reason:raise ValueError(reason)
    result=deepcopy(candidate);rules=[]
    if result['family']=='vllm' and result['parameters']['mode']=='native':
        result['parameters'].update(spec_tokens=16,lookup_min=2,lookup_max=4)
        if result!=candidate:rules.append('inactive_speculative_config')
    return dict(candidate=result,rules=rules)


def native_start():return dict(family='hf_native',parameters={})


def engine_start():
    return dict(family='vllm',parameters=dict(precision='bf16',template=False,mode='native',spec_tokens=16,lookup_min=2,lookup_max=4))


def identity(candidate):
    validate(candidate)
    return hashlib.sha256(json.dumps(candidate,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def bind(candidate,*,source_root,inputs,frames,out,pythons,source_manifest=None,template=None):
    """Bind raw options unchanged. Baselines do not invoke OD normalization."""
    validate(candidate);root=Path(source_root);p=candidate['parameters'];family=candidate['family']
    entry=root/'scripts/streaming'/('impromptu_expanded_hf.py' if family=='hf_native' else 'impromptu_engine_probe.py')
    command=[str(pythons[family]),str(entry),'--inputs',str(inputs),'--out',str(out)]
    dependencies=[entry,Path(inputs)/'manifest.json']
    if family=='vllm':
        if source_manifest is None:raise ValueError('frozen source manifest required; no live clean-tree shortcut')
        command+=['--frames',str(frames),'--source-manifest',str(source_manifest),'--mode',p['mode'],
            '--spec-tokens',str(p['spec_tokens']),'--lookup-min',str(p['lookup_min']),
            '--lookup-max',str(p['lookup_max']),'--repeats','2','--fresh-input-blocks']
        dependencies += [Path(frames),Path(source_manifest)]
        if p['precision']=='fp8':command+=['--quantization','fp8']
        if p['template']:
            if template is None:raise ValueError('frozen template artifact required')
            command+=['--template',str(template)];dependencies.append(Path(template))
    return dict(candidate=deepcopy(candidate),key=identity(candidate),command=command,
        expected_native_failure=native_failure(candidate),
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in dependencies},
        timing_scope='existing worker measured invocation on canonical inputs; raw preparation not yet a common timed boundary',
        status='bound_cpu_not_gpu_validated')
