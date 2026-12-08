"""Held-out cost locality checks for the registered layer precision campaign.

Predictions condition on the observed token path. They do not predict generated
length, request latency without instrumentation, or candidate quality.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


DESIGNS = ('unary', 'previous_layer', 'both_neighbors')


def normalized_designs(job):
    aliases = {'previous': 'previous_layer', 'neighbors': 'both_neighbors'}
    return [aliases.get(value, value) for value in job.get('designs', [job.get('design')])]


def summary(values):
    values = sorted(values)
    if not values:
        return dict(n=0)
    return dict(n=len(values), mean=statistics.mean(values),
                median=statistics.median(values),
                p90=values[max(0, math.ceil(.9*len(values))-1)],
                p95=values[max(0, math.ceil(.95*len(values))-1)], max=max(values))


def pattern(choices, layer, design):
    if design == 'unary':
        return (choices[layer],)
    if design == 'previous_layer':
        return tuple(choices[max(0, layer-1):layer+1])
    if design == 'both_neighbors':
        return tuple(choices[max(0, layer-1):layer+2])
    raise ValueError('unknown design '+design)


def cost_key(row, choices, design, context):
    cache = row['cached_tokens']
    if context == 'decode_cache64' and row['stage'] == 'decode':
        cache //= 64
    elif context != 'exact' and context != 'decode_cache64':
        raise ValueError('unknown context '+context)
    return (row['layer_index'], row['stage'], tuple(row['hidden_shape']),
            row['hidden_dtype'], cache,
            pattern(choices, row['layer_index'], design))


def measured_rows(profile):
    choices = profile['layer_choices']
    rows = []
    for row in profile['rows']:
        if row['request_phase'] != 'measure':
            continue
        i = row['layer_index']
        if row['precision'] != choices[i]:
            raise ValueError('layer precision disagrees with profile identity')
        for key, expected in [('previous_precision', choices[i-1] if i else None),
                              ('next_precision', choices[i+1] if i+1<len(choices) else None)]:
            if row[key] != expected:
                raise ValueError('neighbor precision disagrees with profile identity')
        elapsed = row['cuda_elapsed_ms']
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError('nonpositive or nonfinite layer elapsed time')
        rows.append(row)
    calls = defaultdict(list)
    for row in rows:
        calls[(row['request_index'], row['decoder_call'])].append(row['layer_index'])
    if any(indices != list(range(len(choices))) for indices in calls.values()):
        raise ValueError('incomplete or reordered decoder call')
    return rows


def train_table(profiles, design, context):
    # Balance configurations first; token counts must not set their weight.
    by_key = defaultdict(list)
    for profile in profiles:
        local = defaultdict(list)
        for row in measured_rows(profile):
            local[cost_key(row, profile['layer_choices'], design, context)].append(row['cuda_elapsed_ms'])
        for key, values in local.items():
            by_key[key].append(statistics.median(values))
    return {key: statistics.median(values) for key, values in by_key.items()}


def table_inventory(table):
    groups = defaultdict(list)
    for layer, stage, shape, dtype, cache, local_pattern in table:
        groups[(stage, shape, dtype)].append((layer, cache, local_pattern))
    return dict(local_factor_patterns=len({(key[0], key[-1]) for key in table}),
        context_expanded_entries=len(table),
        by_stage_shape=[dict(stage=stage, hidden_shape=list(shape), hidden_dtype=dtype,
            entries=len(keys), cache_contexts=len({key[1] for key in keys}),
            local_factor_patterns=len({(key[0], key[2]) for key in keys}))
            for (stage, shape, dtype), keys in sorted(groups.items())])


def evaluate_profile(profile, table, design, context):
    rows = measured_rows(profile)
    calls, requests = defaultdict(list), defaultdict(list)
    errors, missed = [], defaultdict(int)
    for row in rows:
        actual = row['cuda_elapsed_ms']
        estimate = table.get(cost_key(row, profile['layer_choices'], design, context))
        if estimate is None:
            missed[row['stage']] += 1
        else:
            errors.append(abs(estimate-actual)/actual)
        values = (actual, estimate)
        calls[(row['request_index'], row['decoder_call'])].append(values)
        requests[(row['repeat'], row['sample_id'])].append(values)

    def sums(groups):
        complete = []
        for key, values in groups.items():
            if all(v[1] is not None for v in values):
                actual = sum(v[0] for v in values)
                estimate = sum(v[1] for v in values)
                complete.append(dict(key=list(key), actual_layer_ms=actual,
                    predicted_layer_ms=estimate, relative_error=(estimate-actual)/actual))
        return dict(total=len(groups), covered=len(complete),
                    absolute_relative_error=summary([abs(v['relative_error']) for v in complete]),
                    sums=complete)

    call_sums, request_sums = sums(calls), sums(requests)
    call_sums['relative_errors'] = [v['relative_error'] for v in call_sums.pop('sums')]
    return dict(rows=len(rows), covered_rows=len(errors), missing_by_stage=dict(missed),
                layer_absolute_relative_error=summary(errors), decoder_calls=call_sums,
                requests=request_sums)


def pair_records(profiled, unprofiled):
    def index(records):
        result = {}
        for row in records:
            if row['phase'] == 'measure':
                key = (row['repeat'], str(row['sample_id']))
                if key in result:
                    raise ValueError('duplicate measured request')
                result[key] = row
        return result
    left, right = index(profiled), index(unprofiled)
    if left.keys() != right.keys():
        raise ValueError('instrumented pair request sets differ')
    pairs = []
    fields = ('answers', 'tokens', 'pixels', 'rng_before', 'rng_after')
    for key, row in left.items():
        other = right[key]
        changed = [field for field in fields if row[field] != other[field]]
        pairs.append(dict(key=list(key), differing_fields=changed,
            profiled_wall_ms=row['wall_ms'], unprofiled_wall_ms=other['wall_ms'],
            wall_ratio=row['wall_ms']/other['wall_ms']))
    return dict(requests=len(pairs), identical=sum(not p['differing_fields'] for p in pairs),
                wall_ratio=summary([p['wall_ratio'] for p in pairs]), pairs=pairs)


def aggregate(evaluated):
    values = list(evaluated.values())
    request_errors = [abs(row['relative_error']) for v in values for row in v['requests']['sums']]
    call_errors = summary([abs(error) for v in values for error in v['decoder_calls']['relative_errors']])
    calls = sum(v['decoder_calls']['total'] for v in values)
    covered = sum(v['decoder_calls']['covered'] for v in values)
    coverage = covered/calls if calls else None
    checks = dict(coverage_at_least_90pct=coverage >= .9 if coverage is not None else None,
                  median_error_at_most_5pct=call_errors['median'] <= .05 if call_errors['n'] else None,
                  p95_error_at_most_15pct=call_errors['p95'] <= .15 if call_errors['n'] else None)
    return dict(heldout_configs=len(values), rows=sum(v['rows'] for v in values),
        covered_rows=sum(v['covered_rows'] for v in values),
        decoder_calls=calls, covered_decoder_calls=covered, decoder_call_coverage=coverage,
        decoder_call_absolute_relative_error=call_errors,
        protocol_checks=checks,
        observed_calls_pass=all(checks.values()) if all(v is not None for v in checks.values()) else None,
        requests=sum(v['requests']['total'] for v in values),
        covered_requests=sum(v['requests']['covered'] for v in values),
        per_config_median_layer_error=summary([v['layer_absolute_relative_error']['median'] for v in values
                                              if v['layer_absolute_relative_error']['n']]),
        request_absolute_relative_error=summary(request_errors))


def analyze(root):
    manifest = json.loads((root/'manifest.json').read_text())
    jobs = manifest['jobs']
    profiles, records, missing, incomplete = {}, {}, [], []
    by_name = {job['name']: job for job in jobs}
    hashes = {'manifest.json': hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()}
    execution_status = {}
    for path in sorted(root.glob('*supervisor/progress.json')):
        for row in json.loads(path.read_text()):
            execution_status[row['name']] = row['status']
    for job in jobs:
        directory = root/job.get('directory', job['name'])
        complete = directory/'complete.json'
        status = execution_status.get(job['name'])
        if not complete.exists() or status not in (None, 'ok'):
            incomplete.append(dict(name=job['name'], role=job['role'],
                execution_status=status or 'pending_or_running', completion_marker=complete.exists()))
            if job['role'] in ('train', 'heldout'):
                missing.append(job['name'])
            continue
        for filename, target in [('profile.json', profiles), ('records.json', records)]:
            path = directory/filename
            if path.exists():
                target[job['name']] = json.loads(path.read_text())
                hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        if job['role'] in ('train', 'heldout') and job['name'] not in profiles:
            missing.append(job['name'])
        if job['name'] in profiles and profiles[job['name']]['layer_choices'] != job['choices']:
            raise ValueError('manifest/profile precision mismatch '+job['name'])
    train_choices = {tuple(j['choices']) for j in jobs if j['role'] == 'train'}
    test_choices = {tuple(j['choices']) for j in jobs if j['role'] == 'heldout'}
    if train_choices & test_choices:
        raise ValueError('heldout configuration leaked into training')
    results = {}
    for design in DESIGNS:
        training_jobs = [j for j in jobs if j['role']=='train' and design in normalized_designs(j)]
        testing_jobs = [j for j in jobs if j['role']=='heldout']
        training = [profiles[j['name']] for j in training_jobs if j['name'] in profiles]
        for context in ('exact', 'decode_cache64'):
            table = train_table(training, design, context)
            evaluated = {j['name']: evaluate_profile(profiles[j['name']], table, design, context)
                         for j in jobs if j['role']=='heldout' and j['name'] in profiles}
            combined = aggregate(evaluated)
            all_profiles_present = len(training)==len(training_jobs) and len(evaluated)==len(testing_jobs)
            results[design+'/'+context] = dict(training_profiles=len(training),
                registered_training_profiles=len(training_jobs), registered_heldout_profiles=len(testing_jobs),
                all_registered_profiles_present=all_profiles_present,
                protocol_pass=combined['observed_calls_pass'] if all_profiles_present else None,
                observed_cost_entries=len(table), cost_table_inventory=table_inventory(table),
                summary=combined, heldout=evaluated)
    pairs = {}
    for job in jobs:
        other = job.get('profile_pair')
        if other and job['name'] in records and other in records:
            if job['choices'] != by_name[other]['choices']:
                raise ValueError('instrumentation pair precision mismatch')
            pairs[job['name']] = pair_records(records[job['name']], records[other])
    noise = {}
    for job in jobs:
        if job['role'] != 'noise' or job['name'] not in profiles:
            continue
        references = [j for j in jobs if j['role']=='train' and j['choices']==job['choices']
                      and j['name'] in profiles]
        if len(references) != 1:
            raise ValueError('noise run needs exactly one training configuration reference')
        ref = references[0]['name']
        table = train_table([profiles[ref]], 'unary', 'exact')
        noise[job['name']] = dict(reference=ref,
            repeated_profile=evaluate_profile(profiles[job['name']], table, 'unary', 'exact'))
        if job['name'] in records and ref in records:
            noise[job['name']]['output_and_wall_pair'] = pair_records(records[job['name']], records[ref])
    return dict(schema_version=1,
        estimand='Layer CUDA event sums conditional on observed token path and tensor/cache shapes',
        context_modes=dict(exact='Exact layer/stage/shape/dtype/cache length',
            decode_cache64='Decode cache length bucket width 64; prefill exact'),
        configuration_weighting='Median within each training configuration, then median across configurations',
        missing_profiles=missing, incomplete_jobs=incomplete, source_sha256=hashes, models=results,
        instrumentation_pairs=pairs, independent_noise_runs=noise)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(models=len(report['models']), missing_profiles=len(report['missing_profiles']),
                         instrumentation_pairs=len(report['instrumentation_pairs']))))


if __name__ == '__main__':
    main()
