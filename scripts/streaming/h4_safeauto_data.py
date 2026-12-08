"""H4 input-provenance audit and deterministic development/census specs (CPU only).

Never reads predictions. Retrieval logs are streamed, retaining only input top-k IDs.
The original G4 probability certificate is not reinterpreted by this exposure audit.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path('/home/stark/overdrive_data/m6_formal_complete')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def group(video):
    return Path(video).stem.rsplit('_', 1)[0]


def input_groups(rows):
    return {group(v) for row in rows for v in row.get('videos', row.get('video', []))}


def unique_files(roots):
    visited = set()
    for root in roots:
        for base, dirs, files in os.walk(root, followlinks=True):
            real = Path(base).resolve()
            if real in visited:
                dirs[:] = []
                continue
            visited.add(real)
            dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__') and not d.startswith(('source', 'controller'))]
            for name in files:
                yield Path(base) / name


def retrieval_ids(path):
    ids = set()
    count = 0
    with Path(path).open() as stream:
        for line in stream:
            if '"topk"' not in line:
                continue
            data = json.loads(line).get('payload', {})
            hits = data.get('topk', [])
            if hits:
                count += 1
                ids.update(str(hit['id']) for hit in hits if isinstance(hit, dict) and 'id' in hit)
    return ids, count


def partition(pool, exposed):
    return ([row for row in pool if row['group'] not in exposed],
            [row for row in pool if row['group'] in exposed])


def development_order(old, selected32, newly_exposed, sealed):
    """Keep original paid 32, then hash-sort exposed groups; never consult outcomes."""
    by_group = {row['group']: row for row in old + newly_exposed}
    eligible = {key: value for key, value in by_group.items()
                if not input_groups([value]) & sealed}
    initial = [eligible[row['group']] for row in selected32 if row['group'] in eligible]
    if len(initial) != len(selected32):
        raise ValueError('Original development inputs touch sealed targets')
    used = {r['group'] for r in initial}
    rest = sorted((r for k, r in eligible.items() if k not in used),
                  key=lambda r: hashlib.sha256(('h4-dev-v1:' + r['group']).encode()).hexdigest())
    return initial + rest


def build_spec(entries, base, source):
    result = deepcopy(base)
    result['sample_ids'] = [str(row['id']) for row in entries]
    result['source'] = source
    upstream = Path(base['upstream'])
    videos = sorted({v for row in entries for v in row['videos']})
    result['video_files'] = {v: dict(bytes=(upstream / v).stat().st_size,
                                    sha256=sha(upstream / v)) for v in videos}
    return result


def cost_plans(cert_rows, populations):
    costs = [r['result']['cost_s'] for r in cert_rows if r['stage'] == 'certification' and r['result']['status'] == 'ok']
    worst = max(costs)
    return dict(source_groups=239, measured_process_cost_s=costs,
                worst_process_s=worst, model='linear complete-process scaling; estimate, not execution cap',
                plans=[dict(population=n, executions=3, estimate_s=3 * worst * n / 239,
                            estimate_plus_50pct_s=4.5 * worst * n / 239) for n in populations])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    g0 = ROOT / 'findings/streaming/g0_data_20261113'
    g4 = ROOT / 'runs/streaming/g4_delivery_20261116_resume'
    pool = read(g0 / 'certification_pool.json')
    old = read(g0 / 'development_pool.json')['entries']
    selected32 = read(g0 / 'sensitivity_development_proposal.json')['entries']
    base = read(g4 / 'certificate_spec.json')
    conversation_digest = sha(base['conversation'])
    if conversation_digest != base['conversation_sha256'] or conversation_digest != pool['conversation_sha256']:
        raise ValueError('Conversation identity differs from frozen source')
    train = read(base['conversation'])
    by_id = {str(row['id']): row for row in train}
    sample_record = read(g4 / 'sample.json')
    if sample_record['pool_sha256'] != sha(g0 / 'certification_pool.json'):
        raise ValueError('G4 draw belongs to a different pool')
    sample = sample_record['entries']
    prior = read(g0 / 'exposure_ledger.json')
    exposed = set(input_groups(old)) | input_groups(sample)
    for spec in prior['specs']:
        conv = {str(r['id']): r for r in read(spec['conversation'])}
        exposed.update(input_groups([conv[str(i)] for i in spec['sample_ids']]))
    # Retain historical input-use receipts even if an old event file was archived/deleted.
    for retrieval_record in prior['retrieval_events']:
        exposed.update(group(by_id[str(i)]['video'][-1]) for i in retrieval_record['sample_ids'])
    evaluation_path = Path(base['conversation']).with_name('conversation_bddx_eval_rag_top2.json')
    exposed.update(input_groups(read(evaluation_path)))
    retrieval = []
    unresolved = []
    archive_before = set(exposed)
    roots = [ROOT / 'runs', ARCHIVE]
    catalog = read(ARCHIVE / 'catalog/source_roots.json')
    roots.extend(Path(v['path']) for v in catalog['formal_run_roots'])
    roots.extend(Path(v) for v in catalog.get('observed_debug_roots', []))
    for path in unique_files(roots):
        if not path.name.startswith('events.adapter.') or path.suffix != '.jsonl' or 'safeauto' not in str(path).lower():
            continue
        ids, count = retrieval_ids(path)
        missing = ids - by_id.keys()
        if missing:
            unresolved.append(dict(path=str(path), unknown_ids=sorted(missing)))
        groups = {group(by_id[i]['video'][-1]) for i in ids & by_id.keys()}
        exposed.update(groups)
        retrieval.append(dict(path=str(path), realpath=str(path.resolve()), sha256=sha(path),
                              retrieval_events=count, sample_ids=sorted(ids), groups=sorted(groups)))
    # Current launched specs contribute input exposure even if a worker later failed.
    from g4_delivery_campaign import recent_specs
    specs = recent_specs(ROOT / 'runs', args.out.resolve())
    for spec in specs:
        conv = {str(r['id']): r for r in read(spec['conversation'])}
        ids = set(map(str, spec['sample_ids']))
        if ids - conv.keys():
            unresolved.append(dict(path=spec['path'], unknown_ids=sorted(ids-conv.keys())))
        exposed.update(input_groups([conv[i] for i in ids & conv.keys()]))
    fresh, removed = partition(pool['entries'], exposed)
    # Verify all local train requests; group candidates use minimum numeric request ID.
    local = {}
    upstream = Path(base['upstream'])
    missing_requests = 0
    for row in sorted(train, key=lambda r: int(r['id'])):
        if not all((upstream / v).is_file() for v in row['video']):
            missing_requests += 1
            continue
        key = group(row['video'][-1])
        local.setdefault(key, dict(group=key, id=str(row['id']), videos=row['video']))
    all_fresh, _ = partition(list(local.values()), exposed)
    sealed = {r['group'] for r in fresh}
    newly_exposed = [row for row in pool['entries'] if row['group'] in exposed]
    development = development_order(old, selected32, newly_exposed, sealed)
    sources = [g0 / 'certification_pool.json', g0 / 'development_pool.json', g0 / 'exposure_ledger.json',
               g0 / 'sensitivity_development_proposal.json', g4 / 'sample.json', g4 / 'certificate_spec.json',
               g4 / 'observations.json', Path(base['conversation']), evaluation_path,
               ARCHIVE / 'catalog/source_roots.json', Path(__file__)]
    status = 'metadata_audited_candidate_pool_not_execution_frozen' if not unresolved else 'blocked_unresolved_provenance'
    receipt = dict(status=status, no_predictions_read=True, scope='repository runs plus archived formal/observed/quarantine and catalog roots; all input top-k IDs',
                   original_population=360, g4_sample=239, nominal_complement=121,
                   original_pool_remaining_after_all_audited_input_use=len(fresh),
                   local_target_groups=len(local), missing_video_requests=missing_requests,
                   all_local_unexposed_target_groups=len(all_fresh), development_groups=len(development),
                   archived_additional_original_pool_groups=sorted({r['group'] for r in pool['entries']} & (exposed-archive_before)),
                   retrieval_files=len(retrieval), retrieval_events=sum(r['retrieval_events'] for r in retrieval),
                   reserved_entries=fresh, unresolved=unresolved, source_sha256={str(p): sha(p) for p in sources},
                   original_G4_inference='Prior input exposure audit is separate from independence of the frozen-candidate random draw; no automatic invalidation asserted.')
    save(args.out / 'h4_input_audit.json', dict(**receipt, retrieval=retrieval, launched_specs=specs))
    for name, entries in [('fresh_pool_proposal', fresh), ('fixed360_census', pool['entries']), ('expanded_development', development), ('other_local_unexposed', all_fresh)]:
        clean = [{k: r[k] for k in ('group', 'id', 'videos')} for r in entries]
        save(args.out / f'h4_{name}.json', dict(status=status if 'fresh' in name else 'metadata_proposal', entries=clean, population=len(clean)))
    if not unresolved:
        for name, entries in [('fresh_census', fresh), ('fixed360_census', pool['entries']),
                              ('dev32', development[:32]), ('dev128', development[:128]), ('dev256', development[:256])]:
            if entries:
                save(args.out / f'h4_{name}_spec.json', build_spec(entries, base, f'H4 CPU proposal {name}; requires candidate/protocol freeze before GPU execution'))
    save(args.out / 'h4_cost_plan.json', cost_plans(read(g4 / 'observations.json'), [len(fresh), 360]))
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('source_sha256', 'archived_additional_original_pool_groups', 'reserved_entries')}, indent=2))


if __name__ == '__main__':
    main()
