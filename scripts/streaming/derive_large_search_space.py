"""Source-backed declaration spaces and CPU reduction evidence, no GPU imports."""
import ast
from collections import Counter
import hashlib
from itertools import product
import json
from math import prod
from pathlib import Path

from conditional_elimination import elimination_shape, profile_cover

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'findings/streaming/large_space_derivation_20261112'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cli(path):
    result = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
            if not node.args or not isinstance(node.args[0],ast.Constant): continue
            flags = [a.value for a in node.args if isinstance(a,ast.Constant)]
            params = {k.arg:ast.literal_eval(k.value) for k in node.keywords
                      if k.arg in ('choices','default','action')}
            result[flags[0]] = dict(flags=flags, line=node.lineno, **params)
    return result


def source(path, symbols=()):
    tree = ast.parse(path.read_text()) if path.suffix=='.py' else None
    positions = {n.name:dict(start=n.lineno,end=n.end_lineno) for n in ast.walk(tree)
                 if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in symbols} if tree else {}
    if set(symbols)-set(positions): raise ValueError('missing source symbol '+str(path))
    return dict(path=str(path),sha256=sha(path),symbols=positions)


def safeauto_domains(options, layers):
    # Enumerated CLI domains come from the parser. The finite keep-last domain
    # covers every meaningful suffix, including the all-kept no-op endpoint.
    return dict(feature=(0,1), prefix=(0,1),
        precision=(None,*options['--weight-quant']['choices']), keep_last=tuple(range(layers+1)),
        scales=(0,1), fold=(0,1), operator=(None,*options['--operator-variant']['choices']),
        tileops=(0,1), decode=(None,*options['--decode-execution']['choices']),
        valid_length=(0,1), prefetch=(0,1), prefetch_mode=tuple(options['--prefetch-mode']['choices']))


def native_failure(o):
    if o['scales'] and o['precision'] is None: return 'scale_requires_quantization'
    if o['tileops'] and o['operator'] is not None: return 'alternative_norm_installers'
    return None


def normalize(o):
    """Only inactive parameters / native norm's unchanged inference forward.

    Conversion with keep_last==N is NOT collapsed: the worker still executes
    conversion, synchronization and empty_cache, which affect build identity.
    """
    o = dict(o)
    if o['precision'] is None: o['keep_last']=0
    if o['decode'] is None: o['valid_length']=0
    if not o['prefetch']: o['prefetch_mode']='overlap'
    if o['operator']=='native': o['operator']=None
    return tuple(o.items())


def connected_space(options, layers):
    domains = safeauto_domains(options,layers)
    raw = prod(map(len,domains.values()))
    rejected, unique, witnesses, groups = Counter(),set(),{},{}
    canonical_rows = []
    # Conservative stage footprint: numerical/operator/graph choices stay in
    # one language group; feature reuse and prefix also share a request factor.
    stage_scopes = [('feature',), ('feature','prefix'),
        ('prefix','precision','keep_last','scales','fold','operator','tileops',
         'decode','valid_length','prefetch','prefetch_mode')]
    for scope in stage_scopes: groups[scope]=set()
    for values in product(*domains.values()):
        o = dict(zip(domains,values)); reason=native_failure(o)
        if reason:
            rejected[reason]+=1; witnesses.setdefault(reason,o); continue
        key=normalize(o)
        if key in unique: continue
        unique.add(key); row=dict(key); canonical_rows.append(row)
        for scope in groups: groups[scope].add(tuple(row[k] for k in scope))
    old = json.loads((ROOT/'scripts/streaming/program_descriptions/safeauto.json').read_text())
    from frame_program import instantiate
    coverage=[]
    for row in instantiate(old)['candidates']:
        v=row['options']; o={k:vs[0] for k,vs in domains.items()}
        o.update(feature=v['feature'],prefix=v['prefix'],precision=None if v['precision']=='fp16' else v['precision'],
                 scales=v['scales'],decode='graph' if v['graph'] else None,valid_length=v['graph'])
        coverage.append(dict(old_key=row['key'],covered=normalize(o) in unique))
    return dict(domains=domains, raw_cli=raw, after_native=raw-sum(rejected.values()),
        rejected_native=dict(rejected),native_witnesses=witnesses,
        unique_inference_recipes=len(unique), inactive_aliases=raw-sum(rejected.values())-len(unique),
        after_semantic=raw-sum(rejected.values()),
        local_cost_tables=[dict(scope=s,entries=len(v)) for s,v in groups.items()],
        conditional_cost_entries=sum(map(len,groups.values())),
        retained_joint_factors='All language numerical/operator choices remain jointly represented; no quality independence assumed.',
        old_catalog_coverage=coverage,
        canonical_sha256=hashlib.sha256(json.dumps(canonical_rows,sort_keys=True).encode()).hexdigest(),
        candidate_measurements=0)


def layer_binding(choices):
    """Backend-region API binding; no uniform-layer precision assumption."""
    if not choices or any(q not in ('fp16','nf4','fp4') for q in choices):
        raise ValueError('invalid layer precision')
    return '''def setup(context):
    import torch
    from execution_tools import apply
    layers = context['model'].get_model().layers
    choices = %r
    assert len(layers) == len(choices)
    for layer, precision in zip(layers, choices):
        if precision != 'fp16':
            apply(precision + '_weights', torch.nn.ModuleList([layer]),
                  dict(immutable_weights=True, fp16_linear_region=True))
''' % (tuple(choices),)


def semantic_catalog(path):
    """Reproduce the original tool declaration, without inventing bad options."""
    from toolbox_registry import Tool, instantiate
    nodes = ast.walk(ast.parse(path.read_text()))
    assignments_by_name = {}
    for n in nodes:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
            assignments_by_name.setdefault(n.targets[0].id,n.value)
    tools = [Tool(*(ast.literal_eval(a) for a in call.args),
                  **{k.arg:ast.literal_eval(k.value) for k in call.keywords})
             for call in assignments_by_name['tools'].elts]
    facts = {k.arg:ast.literal_eval(k.value) for k in assignments_by_name['facts'].keywords}
    accepted,rejected=instantiate(tools,facts)
    native_count=sum(all(not v or all(values[[t.key for t in tools].index(dep)] for dep in tool.dependencies)
                         for tool,v in zip(tools,values)) for values in product((0,1),repeat=len(tools)))
    return dict(raw=prod(1+len(t.choices) for t in tools), after_dependencies=native_count,
                after_semantics=len(accepted),facts=facts,accepted=accepted,rejected=rejected,
                source=str(path), relation='Independent existing declaration; not multiplied into the complete request-video CLI table.')


def precision_space(inventory, layers):
    names = [r['name'] for r in inventory['modules']]
    by_layer = Counter(int(n.split('.')[0]) for n in names)
    assert set(by_layer)==set(range(layers)) and len(set(names))==len(names)
    sizes = {f'L{i}':('fp16','nf4','fp4') for i in range(layers)}
    keys=list(sizes)
    unary=[(k,) for k in keys]
    neighbor=unary+[(a,b) for a,b in zip(keys,keys[1:])]
    previous=[(keys[0],)]+list(zip(keys,keys[1:]))
    both_sides=[tuple(keys[max(0,i-1):min(layers,i+2)]) for i in range(layers)]
    designs={}
    binding_dir=OUT/'profile_bindings';binding_dir.mkdir(exist_ok=True)
    bound={}
    for name, scopes in [('unary',unary),('previous_layer',previous),('both_neighbors',both_sides)]:
        cover=profile_cover(sizes,scopes)
        assert all({tuple(row[k] for k in s) for row in cover['rows']}==set(product(*(sizes[k] for k in s))) for s in scopes)
        bindings=[]
        for row in cover['rows']:
            choices=[row[k] for k in keys]
            key=hashlib.sha256(json.dumps(choices).encode()).hexdigest()[:16]
            text=layer_binding(choices);compile(text,key,'exec')
            path=binding_dir/(key+'.py');path.write_text(text)
            bound[key]=dict(file=str(path.relative_to(OUT)),sha256=sha(path))
            bindings.append(key)
        designs[name]=dict(scopes=scopes,cost_entries=sum(prod(len(sizes[k]) for k in s) for s in scopes),
                           **cover,coverage_verified=True,bindings=bindings)
    native = ['fp16']*layers
    examples = dict(native=native,nf4=['nf4']*layers,fp4=['fp4']*layers,
        mixed=[('fp16','nf4','fp4')[i%3] for i in range(layers)])
    for name, choices in examples.items():
        text=layer_binding(choices);compile(text,name,'exec')
        (OUT/(name+'_layer_binding.py')).write_text(text)
    suffix = {tuple([q]*(layers-k)+['fp16']*k) for q in ('nf4','fp4') for k in range(layers+1)}
    return dict(layers=layers, linear_sites=len(names), projections_per_layer=dict(by_layer),
        raw_two_quantizer_bits_per_layer=4**layers,
        after_native_exclusive_precision=3**layers,
        native_rule='Both quantizers target the same Linear: after first conversion, exact Linear/dtype guard rejects re-quantization.',
        uniform_and_suffix_family=len(suffix),
        suffix_family_is_subset_not_safe_reduction=True,
        full_layer_space_bindings='uses execution_tools.apply on a ModuleList containing each original layer; no GPU execution this round',
        module_level_supported_sites=len(names),module_level_precision_assignments=3**len(names),
        module_level_status='backend target-region capability; no new per-module candidate driver generated',
        unary_model=elimination_shape(sizes,unary,keys),
        adjacent_coupling_model=elimination_shape(sizes,neighbor,keys),
        global_quality_factor=elimination_shape(sizes,unary+[tuple(keys)],keys),
        quality='Complete-candidate quality is not a measured separable factor; no claim of solving qualified global optimum from 96 latency entries.',
        profile_designs=designs,
        profile_bindings=bound,
        profile_requirement='Instrument individual stages during each full assignment; check omitted context on separately chosen joint configurations. Pattern coverage alone does not identify arbitrary global costs.',
        performance_prunes=0,examples=examples)


def flashdrive_space(root):
    tree=ast.parse((root/'scripts/infer.py').read_text())
    vals={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
          and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('DIFFUSION_STEPS','CACHE_STEPS')}
    n=vals['DIFFUSION_STEPS']; official=set(vals['CACHE_STEPS'])
    # This is an upstream-native invalid option, not an OverDrive-only fact.
    return dict(steps=n,all_step_subsets=2**n,after_cached_value_defined=2**(n-1),
        rule='step 0 cannot reuse an uninitialized velocity; explicit upstream guard',
        official=sorted(official),official_covered=0 not in official and official<set(range(n)),
        unchanged_output_contract='Only cache_steps=[] has no approximate reuse; other 127 remain numeric candidates.',
        performance_or_quality_prunes=0,
        parameter_dependencies='x and t change; latest actually computed velocity persists across a run of cached steps')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    worker=ROOT/'scripts/streaming/safeauto_toolbox_worker.py'
    spec_path=ROOT/'runs/streaming/toolbox_20261030/safeauto_spec.json'
    spec=json.loads(spec_path.read_text()); config=Path(spec['model_path'])/'config.json'
    layers=json.loads(config.read_text())['num_hidden_layers']
    inv_path=ROOT/'runs/streaming/safeauto_quant_20261102/nf4_query/quantization.json'
    flash=ROOT/'runs/streaming/flashdrive_source_26265174'
    options=cli(worker)
    inputs=[(worker,('main',)),(config,()),(inv_path,()),(spec_path,()),
        (ROOT/'scripts/streaming/execution_tools.py',('apply',)),
        (ROOT/'scripts/streaming/weight_quant_tool.py',('replace_linears',)),
        (ROOT/'scripts/streaming/operator_tile_probe.py',('install',)),
        (ROOT/'scripts/streaming/safeauto_toolbox_campaign.py',('main',)),
        (ROOT/'scripts/streaming/static_decode_graph.py',('StaticDecode',)),
        (ROOT/'scripts/streaming/weight_prefetch.py',('LayerPrefetch',)),
        (Path(spec['upstream'])/'llava/model/builder.py',('load_pretrained_model',)),
        (Path('/home/stark/Tools/anaconda3/envs/safeauto/lib/python3.10/site-packages/bitsandbytes/nn/modules.py'),('Linear4bit',)),
        (ROOT/'runs/streaming/tile_extended_20261102/prefetch.ptx',()),
        (ROOT/'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so',()),
        (ROOT/'runs/streaming/tileops_direct_20261102/rms_rows.ptx',()),
        (ROOT/'runs/streaming/tileops_direct_20261102/rms.ptx',()),
        (ROOT/'runs/streaming/tileops_direct_20261102/rms_small.ptx',()),
        (flash/'flashdrive/diffusion.py',('euler_with_cache',)),(flash/'scripts/infer.py',()),
        (Path(__file__),()),(ROOT/'scripts/streaming/conditional_elimination.py',())]
    result=dict(version='L0-L5-CPU-v1', connected_safeauto=connected_space(options,layers),
        layer_precision=precision_space(json.loads(inv_path.read_text()),layers),
        semantic_catalog=semantic_catalog(ROOT/'scripts/streaming/safeauto_toolbox_campaign.py'),
        flashdrive=flashdrive_space(flash),
        sources=[source(p,s) for p,s in inputs], cli_inventory=options,
        fixed_context=dict(request_video=True,batch=1,seed=3010,weights=spec['model_path'],
            bnb_stream_bridge='fixed for quantized CUDA execution, not a search axis',
            periods_and_budgets='task conditions, never multiplied into implementation counts'),
        excluded_cli_roles=dict(io=['--out','--spec','--inputs'],identity=['--seed'],
            diagnostics=['--profile-request','--nsys-request','--mlp-probe-library'],
            measurement=['--warm-all'],
            separate_stage_probe=['--sm-pair-bridge','--sm-membership-ptx','--sm-reverse'],
            separately_declared_preprocessing=['--options preprocess_reuse (pure prefix)', '--request-video fixed upstream contract'],
            artifacts=['--bnb-stream-bridge','--prefetch-ptx','--tileops-rms-ptx']),
        proof_source='https://ics.uci.edu/~dechter/publications/r76A.pdf', gpu_launches=0)
    cfg=json.loads(config.read_text())
    kv_bytes=2*layers*cfg['num_key_value_heads']*(cfg['hidden_size']//cfg['num_attention_heads'])*2
    result['resource_lower_bound']=dict(tool='static_decode_graph.StaticDecode',
        source_parameter='capacity',bytes_per_capacity_token=kv_bytes,device_budget_bytes=24*1024**3,
        largest_capacity_not_excluded_by_kv_alone=24*1024**3//kv_bytes,
        rule='Exclude a fixed-capacity branch if mandatory KV alone exceeds device budget; excludes all quantization/operator descendants with this FP16 KV layout.',
        surviving_branch='Passing this bound does not establish memory feasibility: weights, original prefill KV and scratch allocations also need space.',
        applies_to='this explicit batch-one FP16 static-KV layout; layout/dtype changes reopen the bound')
    (OUT/'derivation.json').write_text(json.dumps(result,indent=2)+'\n')
    s=result['connected_safeauto'];q=result['layer_precision'];f=result['flashdrive']
    print(json.dumps(dict(raw=s['raw_cli'],native=s['after_native'],unique=s['unique_inference_recipes'],
        local_entries=s['conditional_cost_entries'],semantic_catalog=result['semantic_catalog']['after_semantics'],
        layer_choices=q['after_native_exclusive_precision'],layer_unary_entries=q['unary_model']['input_factor_entries'],
        layer_pair_entries=q['adjacent_coupling_model']['input_factor_entries'],cache_choices=f['after_cached_value_defined'],gpu=0)))


if __name__=='__main__': main()
