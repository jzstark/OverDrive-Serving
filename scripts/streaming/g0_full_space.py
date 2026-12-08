"""Source-backed tagged declaration space and lazy SafeAuto bindings.

Public declarations/native checks are separate from OverDrive normalization.
The two precision parameterizations are alternatives, never multiplied together.
No GPU dependency is imported and no model is launched here.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import product
import json
from math import prod
from pathlib import Path

from derive_large_search_space import cli, safeauto_domains

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = Path(__file__).resolve().parent
PRECISIONS = ('fp16', 'nf4', 'fp4')
COMMON_KEYS = ('feature', 'prefix', 'scales', 'fold', 'operator', 'tileops',
               'decode', 'valid_length', 'prefetch', 'prefetch_mode')
ARTIFACTS = dict(
    bnb_stream_bridge=ROOT/'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so',
    prefetch_ptx=ROOT/'runs/streaming/tile_extended_20261102/prefetch.ptx',
    tileops_rms_ptx=ROOT/'runs/streaming/tileops_direct_20261102/rms_rows.ptx')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def domains(layers=32):
    options = cli(SOURCE_DIR/'safeauto_toolbox_worker.py')
    old = safeauto_domains(options, layers)
    common = {key: old[key] for key in COMMON_KEYS}
    return dict(legacy=old, layerwise=dict(common, **{f'L{i}': PRECISIONS for i in range(layers)}))


def validate(candidate, layers=32):
    """Shared finite declaration checks followed by native installer conditions."""
    family = candidate.get('family')
    if family not in ('legacy', 'layerwise'):
        return ['unknown_precision_parameterization']
    values = candidate.get('parameters', {})
    declared = domains(layers)[family]
    if set(values) != set(declared):
        return ['missing_or_unknown_parameters']
    if any(not any(type(value) is type(option) and value == option for option in declared[key])
           for key, value in values.items()):
        return ['parameter_outside_shared_declared_domain']
    failures = []
    if family == 'legacy' and values['scales'] and values['precision'] is None:
        failures.append('legacy_scale_requires_quantization_flag')
    if values['tileops'] and values['operator'] is not None:
        failures.append('alternative_norm_installers')
    return failures


def raw_count(layers=32):
    return {family: prod(map(len, fields.values())) for family, fields in domains(layers).items()}


def candidate_at(index, layers=32):
    """Mixed-radix unranking; memory is linear in the number of variables."""
    counts = raw_count(layers)
    if not isinstance(index, int) or not 0 <= index < sum(counts.values()):
        raise IndexError(index)
    family = 'legacy' if index < counts['legacy'] else 'layerwise'
    if family == 'layerwise':
        index -= counts['legacy']
    fields = domains(layers)[family]
    values = {}
    for key, options in reversed(list(fields.items())):
        index, offset = divmod(index, len(options))
        values[key] = options[offset]
    return dict(family=family, parameters={key: values[key] for key in fields})


def native_start(layers=32):
    return dict(family='legacy', parameters={key: options[0] for key, options in domains(layers)['legacy'].items()})


def precision_choices(candidate, layers=32):
    values = candidate['parameters']
    if candidate['family'] == 'layerwise':
        return [values[f'L{i}'] for i in range(layers)]
    if values['precision'] is None:
        return ['fp16']*layers
    kept = values['keep_last']
    return [values['precision']]*(layers-kept)+['fp16']*kept


def identity(candidate):
    return hashlib.sha256(json.dumps(candidate, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def normalize_for_overdrive(candidate, layers=32):
    """Inference aliases only; original build identity/cost stays in receipts.

    Parameterization families are not merged: their construction traces differ.
    """
    failures = validate(candidate, layers)
    if failures:
        raise ValueError(failures)
    values = dict(candidate['parameters'])
    rules = []
    def change(key, value, rule):
        if values[key] != value:
            values[key] = value
            rules.append(rule)
    if candidate['family'] == 'legacy' and values['precision'] is None:
        change('keep_last', 0, 'inactive_suffix_without_quantization')
    if values['decode'] is None:
        change('valid_length', 0, 'inactive_length_without_static_decode')
    if not values['prefetch']:
        change('prefetch_mode', 'overlap', 'inactive_prefetch_mode')
    if values['operator'] == 'native':
        change('operator', None, 'native_operator_keeps_forward')
    if candidate['family'] == 'layerwise' and all(q == 'fp16' for q in precision_choices(candidate, layers)):
        change('scales', 0, 'no_quantized_modules_scale_install_noop')
    canonical = dict(family=candidate['family'], parameters=values)
    return dict(candidate=canonical, rules=rules, inference_key=identity(canonical),
                original_build_key=identity(candidate), semantic_exclusions=0,
                build_cost_policy='retain actual construction/check cost; do not replace it with canonical cost')


def bind(candidate, *, spec, out, python, source_dir=None, artifacts=None, layers=32):
    """Create a command/materialization plan for one raw declaration, no launch."""
    failures = validate(candidate, layers)
    if failures:
        return dict(status='native_rejected', reasons=failures, raw_key=identity(candidate), command=None)
    if layers != 32:
        raise ValueError('current GPU adapter has exactly 32 decoder layers')
    source_dir = Path(source_dir) if source_dir else SOURCE_DIR
    if artifacts is None:
        raise ValueError('campaign must supply explicit absolute artifact paths')
    values = candidate['parameters']
    worker = source_dir/('safeauto_toolbox_worker.py' if candidate['family']=='legacy' else 'safeauto_delivery_worker.py')
    if not worker.is_file():
        return dict(status='binding_pending', missing=[str(worker)], raw_key=identity(candidate), command=None)
    options = {name: 'on' for key, name in [('feature', 'feature_reuse'), ('prefix', 'prefix_kv')] if values[key]}
    command = [str(python), str(worker.resolve()), '--out', str(Path(out).resolve()),
               '--spec', str(Path(spec).resolve()), '--options', json.dumps(options),
               '--request-video', '--warm-all', '--seed', '3010']
    files = {}
    if candidate['family'] == 'legacy':
        if values['precision'] is not None:
            command += ['--weight-quant', values['precision']]
        command += ['--quant-keep-last', str(values['keep_last'])]
    else:
        path = Path(out).resolve().with_name(Path(out).name+'_choices.json')
        files[str(path)] = precision_choices(candidate, layers)
        command += ['--layer-choices', str(path)]
    needed = ['bnb_stream_bridge']
    for key, flag in [('scales','--precompute-quant-scales'), ('fold','--fold-rms'),
                      ('valid_length','--decode-valid-length')]:
        if values[key]:
            command.append(flag)
    for key, flag in [('operator','--operator-variant'), ('decode','--decode-execution')]:
        if values[key] is not None:
            command += [flag, values[key]]
    command += ['--prefetch-mode', values['prefetch_mode']]
    if values['prefetch']:
        needed.append('prefetch_ptx')
    if values['tileops']:
        needed.append('tileops_rms_ptx')
    if any(key in artifacts and not Path(artifacts[key]).is_absolute() for key in needed):
        raise ValueError('campaign artifact paths must be absolute')
    missing = [key for key in needed if key not in artifacts or not Path(artifacts[key]).is_file()]
    dependencies = [Path(artifacts[key]) for key in needed if key in artifacts]
    if values['tileops'] and 'tileops_rms_ptx' in artifacts:
        # ExportedRMS loads these siblings in addition to the CLI's rows kernel.
        siblings = [Path(artifacts['tileops_rms_ptx']).with_name(name)
                    for name in ('rms.ptx', 'rms_small.ptx')]
        dependencies.extend(siblings)
        missing.extend(str(path) for path in siblings if not path.is_file())
    if missing:
        return dict(status='binding_pending', missing=missing, raw_key=identity(candidate), command=None)
    for key in needed:
        command += ['--'+key.replace('_', '-'), str(Path(artifacts[key]).resolve())]
    return dict(status='bound_cpu', raw_key=identity(candidate), command=command, json_files=files,
        source_sha256={str(path.resolve()): digest(path) for path in sorted(source_dir.glob('*.py'))},
        source_identity_scope='all Python files in the shared streaming source directory; freeze before G3',
        artifact_sha256={str(path.resolve()): digest(path) for path in dependencies},
        gpu_validation='G1 pending; successful binding does not promise build/quality success',
        no_normalization_applied=True)


def counts(layers=32):
    fields = domains(layers)
    rejected, canonical = Counter(), set()
    for values in product(*fields['legacy'].values()):
        c = dict(family='legacy', parameters=dict(zip(fields['legacy'], values)))
        reasons = validate(c, layers)
        if reasons:
            rejected[reasons[0]] += 1
        else:
            canonical.add(normalize_for_overdrive(c, layers)['inference_key'])
    # Only common choices are enumerated, never the 3**layers assignments.
    common = {key: fields['layerwise'][key] for key in COMMON_KEYS}
    local_counts = {}
    for precision in ('fp16', 'nf4'):
        valid, unique = 0, set()
        for values in product(*common.values()):
            c = dict(family='layerwise', parameters=dict(zip(common, values), **{f'L{i}':precision for i in range(layers)}))
            if not validate(c, layers):
                valid += 1
                unique.add(normalize_for_overdrive(c, layers)['inference_key'])
        local_counts[precision] = dict(native_valid=valid, aliases=len(unique))
    raw = raw_count(layers)
    q = len(PRECISIONS)**layers
    legacy = dict(raw=raw['legacy'], native_valid=raw['legacy']-sum(rejected.values()),
                  native_rejections_first_match=dict(rejected), semantic_exclusions=0,
                  after_semantic=raw['legacy']-sum(rejected.values()), inference_classes=len(canonical))
    layer = dict(raw=raw['layerwise'], native_valid=local_counts['nf4']['native_valid']*q,
        semantic_exclusions=0, after_semantic=local_counts['nf4']['native_valid']*q,
        inference_classes=local_counts['fp16']['aliases']+(q-1)*local_counts['nf4']['aliases'],
        precision_assignments=q, common_choices_per_assignment=prod(map(len,common.values())),
        native_valid_common_choices=local_counts['nf4']['native_valid'],
        canonical_common_with_quantization=local_counts['nf4']['aliases'],
        canonical_common_all_fp16=local_counts['fp16']['aliases'])
    return dict(legacy=legacy, layerwise=layer,
        tagged_union=dict(raw=sum(raw.values()), native_valid=legacy['native_valid']+layer['native_valid'],
            semantics_removed=0, within_family_inference_classes=legacy['inference_classes']+layer['inference_classes'],
            interpretation='sum of mutually exclusive construction parameterizations; cross-family aliases retained'),
        first_g1_subfamily=dict(fixed=dict(fold=0,operator=None,tileops=0,prefetch=0,prefetch_mode='overlap'),
            raw=48*q, native_valid=48*q, inference_classes=20*(2*q-1),
            role='backend wiring pilot subset only; not the full G0 input'))


def declaration(layers=32):
    old_cli = cli(SOURCE_DIR/'safeauto_toolbox_worker.py')
    common_source = 'scripts/streaming/safeauto_toolbox_worker.py'
    return dict(schema_version=1, name='SafeAuto request-video full bound tool family',
        representation='tagged_union', layer_count=layers, families=domains(layers),
        fixed_context=dict(batch=1, request_video=True, seed=3010, warm_all=True,
            bnb_bridge='same registered artifact for every candidate',
            period_and_quality_budget='task conditions, not configuration multipliers'),
        native_conditions=[dict(family='legacy', condition='scales == 0 or precision != null',
            source=common_source, anchor="assert args.weight_quant in ('nf4','fp4')"),
            dict(family='both', condition='tileops == 0 or operator == null',
                 source=common_source, anchor='assert not args.operator_variant')],
        precision_parameterizations=dict(legacy='weight_quant plus keep_last 0..32; unchanged old worker construction',
            layerwise='32 independent fp16/nf4/fp4 variables; scale install skips FP16 layers, zero-module installation is a native no-op'),
        domain_provenance=dict(categorical='worker CLI choices',binary='presence or absence of a flag/option',
            keep_last=dict(kind='shared finite representative encoding, not a native bounds check',
                values='0..32', source='weight_quant_tool.replace_linears',
                rationale='all retained suffix sizes; negative integers act like 0 and integers above 32 like 32',
                native_cli='accepts int; no explicit range assertion'),
            layers='32 independent precision entries required by the layerwise constructor'),
        source_mapping={key:dict(source=common_source, **value) for key,value in old_cli.items()},
        support=dict(legacy='existing complete request worker',
            layerwise='safeauto_delivery_worker source binding; G1 combined-backend GPU validation pending',
            unconnected_or_separate=[
                dict(item='224 independent projection precision choices',state='backend region API exists; no module-level driver here'),
                dict(item='preprocess_reuse',state='separate preprocessing contract; request-video forbids it; not multiplied into this family'),
                dict(item='SM partition/membership/reverse',state='separate stage-pair probe, not this complete request driver'),
                dict(item='persistent MLP',state='diagnostic early-return probe; not a full-request implementation'),
                dict(item='static KV capacity',state='tool API exposes parameter; current worker fixes 2048'),
                dict(item='prefetch max_bytes',state='tool API exposes parameter; current worker fixes 0 (all eligible tensors)'),
                dict(item='lm_head pruning/other graph rewrites',state='not an independent option in this request worker')]),
        excluded_cli_roles=dict(inputs=['--out','--spec'], fixed=['--request-video','--seed','--warm-all','--bnb-stream-bridge'],
            diagnostics=['--profile-request','--nsys-request','--layer-profile-output'],
            separate_program=['--sm-pair-bridge','--sm-membership-ptx','--sm-reverse','--mlp-probe-library']),
        no_profile_or_winner_data=True)


def information_contract():
    return dict(schema_version=1,
        common_inputs=['space.json and hash','original program and tool source','native parameter checks',
                       'same native initial candidate','registered development inputs and quality gate','own paid observations'],
        ordinary_forbidden_inputs=['od_rules.json','OverDrive normalized catalog','OverDrive factor groups',
            'OverDrive cost/quality sensitivity profiles','historical winners','unqueried outcomes','final certification data'],
        overdrive_additional_processing=['derive semantic applicability/aliases from program facts',
            'construct conditional factors','build paid cost and quality sensitivity profiles','joint validation'],
        charging='charge actual CPU checking, construction, warmup, execution, validation and confirmation; no fake GPU cost for CPU rejection',
        native_condition_capability='available equally to baseline native parameter handling; not an OverDrive-only credit',
        data_roles=dict(development='registered before G2/G3; prior 456 census identities are already observed',
            certification='separate frozen inputs; selection cannot read results',
            old_lgp_profiles='historical development evidence only; not free cold-start measurements'),
        subset_rule='G1 pilot subset is wiring validation; G3 methods receive the identical full declaration hash')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    artifacts = dict(space=declaration(), counts=counts(), information_contract=information_contract(),
        od_rules=dict(semantic_exclusions=0, performance_prunes=0,
            aliases=['inactive_suffix_without_quantization','inactive_length_without_static_decode',
                     'inactive_prefetch_mode','native_operator_keeps_forward','no_quantized_modules_scale_install_noop'],
            scope='inference aliases only; retain original build identities/costs; no cross-family merging'))
    for name, value in artifacts.items():
        (args.out/(name+'.json')).write_text(json.dumps(value, indent=2)+'\n')
    sources = ['g0_full_space.py','safeauto_toolbox_worker.py','safeauto_delivery_worker.py',
               'safeauto_layer_precision_worker.py','quant_scale_precompute.py','static_decode_graph.py',
               'weight_prefetch.py','operator_tile_probe.py','weight_quant_tool.py','fold_rms_weights.py',
               'tileops_rms_runtime.py','derive_large_search_space.py','execution_tools.py',
               'prefix_kv_reuse.py','bnb_stream_bridge.py']
    (args.out/'sources.json').write_text(json.dumps({name:dict(exists=(ROOT/'scripts/streaming'/name).exists(),
        sha256=digest(ROOT/'scripts/streaming'/name) if (ROOT/'scripts/streaming'/name).exists() else None) for name in sources},indent=2)+'\n')
    print(json.dumps(artifacts['counts']))


if __name__ == '__main__':
    main()
