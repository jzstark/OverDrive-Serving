"""Frozen mixed-precision finite-pool census; prepare never starts a GPU job."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time

from analyze_interaction_matrix import checks
from toolbox_supervisor import save

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ('answers', 'tokens', 'pixels', 'rng_before', 'rng_after')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tower_inventory(upstream, config):
    towers, pending = {}, {}
    for key in ('mm_image_tower', 'mm_video_tower'):
        directory = Path(config[key])
        if not directory.is_absolute():
            directory = upstream/directory
        if not directory.is_dir():
            raise ValueError('missing actual vision tower: '+str(directory))
        visited, paths = set(), []
        for parent, folders, filenames in os.walk(directory, followlinks=True):
            resolved = str(Path(parent).resolve())
            if resolved in visited:
                folders.clear(); continue
            visited.add(resolved)
            folders[:] = [name for name in folders if not name.startswith('.')]
            for name in filenames:
                path = Path(parent)/name
                if path.suffix not in ('.bin','.safetensors','.json','.model','.txt','.py','.pt','.pth'):
                    continue
                stat = path.stat()
                pending[str(path)] = dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
                    resolved_path=str(path.resolve()),kind='vision_tower')
                paths.append(str(path))
        if not any(Path(name).suffix in ('.bin','.safetensors','.pt','.pth') for name in paths):
            raise ValueError('vision tower contains no weight files')
        towers[key] = dict(config_value=config[key],path=str(directory),resolved_path=str(directory.resolve()),files=sorted(paths))
    return towers, pending


def ledger(directory, ids):
    if not (directory/'complete.json').exists():
        raise ValueError('missing worker completion marker')
    rows = [r for r in read(directory/'records.json') if r['phase'] == 'measure']
    expected = {(str(sid), repeat) for sid in ids for repeat in (0, 1)}
    keys = [(str(r['sample_id']), r['repeat']) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('incomplete or duplicated census ledger')
    for row in rows:
        if not all(len(row[field]) == 3 for field in ('answers', 'tokens', 'pixels')):
            raise ValueError('expected all three questions')
        if not math.isfinite(row['wall_ms']) or row['wall_ms'] <= 0:
            raise ValueError('invalid wall timing')
    index = dict(zip(keys, rows))
    repeated = {str(sid): all(index[str(sid), 0][field] == index[str(sid), 1][field]
                              for field in FIELDS) for sid in ids}
    return rows, repeated


def summarize_groups(population, native, mixed, native_repeat, mixed_repeat):
    result = checks('safeauto', mixed, native)
    by_id = {}
    for row in result['checks']:
        by_id.setdefault(row['request'][1], []).append(row)
    groups = []
    for target in population:
        sid = str(target['id']); details = by_id[sid]
        groups.append(dict(id=sid, group=target['group'], prior_use=target['prior_use'],
            event=not all(row['bounded'] for row in details),
            strict_event=not all(row['exact'] for row in details),
            native_reproducible=native_repeat[sid], mixed_reproducible=mixed_repeat[sid],
            checks=details))
    summaries = {}
    for label in ('all_456', 'previous_qualification_used', 'not_used_in_previous_qualification'):
        subset = groups if label == 'all_456' else [g for g in groups if g['prior_use'] == label]
        count = len(subset)
        failures = sum(g['event'] for g in subset)
        summaries[label] = dict(groups=count, events=failures,
            event_rate=failures/count if count else None,
            strict_events=sum(g['strict_event'] for g in subset),
            native_reproducible=all(g['native_reproducible'] for g in subset),
            mixed_reproducible=all(g['mixed_reproducible'] for g in subset))
    reproducible = all(g['native_reproducible'] and g['mixed_reproducible'] for g in groups)
    return dict(status='complete', scope='census of frozen finite pool; fixed requests and seeds',
        inference='observed full-population event rate; no new random-sample or unseen-population certificate',
        summaries=summaries, groups=groups,
        mean_ms=dict(native=statistics.mean(r['wall_ms'] for r in native),
                     mixed=statistics.mean(r['wall_ms'] for r in mixed)),
        budget_decisions=[dict(alpha=a,qualified=reproducible and summaries['all_456']['event_rate'] <= a)
                          for a in (.01, .025, .05)])


def prepare(out, campaign):
    out.mkdir(parents=True, exist_ok=False)
    source = out/'source'; source.mkdir()
    for path in sorted((ROOT/'scripts/streaming').glob('*.py')):
        shutil.copy2(path, source/path.name)
    old_path = ROOT/'runs/streaming/safeauto_certificate_20261103/frozen.json'
    usage_path = ROOT/'findings/streaming/safeauto_certificate_usage_20261103.json'
    proposal_path = ROOT/'findings/streaming/layer_precision_profile_20261112/cost_proposals_all_questions_20261112.json'
    old, usage, proposals = read(old_path), read(usage_path), read(proposal_path)
    candidate = next(p for p in proposals['proposals'] if p['design']=='previous_layer' and p['context']=='exact')
    choices = candidate['choices']
    if candidate['status'] != 'supported' or Counter(choices) != Counter(fp16=9, nf4=9, fp4=14):
        raise ValueError('wrong frozen mixed candidate')
    prior = set(usage['observed_groups']); unseen = set(usage['unobserved_groups'])
    population = [dict(row, prior_use='previous_qualification_used' if row['group'] in prior else 'not_used_in_previous_qualification')
                  for row in old['pool']]
    if len(population)!=456 or len(prior)!=418 or len(unseen)!=38 or prior & unseen:
        raise ValueError('unexpected frozen population partition')
    if {p['group'] for p in population} != prior | unseen:
        raise ValueError('usage registry does not partition population')
    spec = read(ROOT/'runs/streaming/safeauto_certificate_20261103/source/spec.json')
    numeric_spec_path = ROOT/'runs/streaming/interaction_20261103/numeric_certificate/spec.json'
    known_videos = dict(spec['video_files'])
    known_videos.update(read(numeric_spec_path)['video_files'])
    spec.update(sample_ids=[p['id'] for p in population],
        source='456-group finite-pool census; 418 targets used in previous qualification and 38 not used in previous qualification; BDD-X training-source pool')
    upstream = Path(spec['upstream'])
    videos = sorted({v for p in population for v in p['videos']})
    spec['video_files'] = {v:dict(bytes=(upstream/v).stat().st_size,
        sha256=known_videos.get(v,{}).get('sha256')) for v in videos}
    pending_files = {str(upstream/v):dict(bytes=(upstream/v).stat().st_size,
        mtime_ns=(upstream/v).stat().st_mtime_ns) for v in videos if spec['video_files'][v]['sha256'] is None}
    towers, tower_files = tower_inventory(upstream,read(Path(spec['model_path'])/'config.json'))
    pending_files.update(tower_files)
    upstream_python = {str(path):sha(path) for path in sorted(upstream.rglob('*.py')) if path.is_file()}
    upstream_git = dict(head=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip(),
        dirty=subprocess.check_output(['git','-C',str(upstream),'status','--porcelain'],text=True))
    save(out/'spec.json', spec)
    save(out/'native_choices.json', ['fp16']*32)
    save(out/'mixed_choices.json', choices)
    bridge = ROOT/'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so'
    shutil.copy2(bridge, out/'bnb_stream_bridge.so')
    prior_ledgers = [campaign/name/'progress.json' for name in ('pilot_supervisor','rest_supervisor','confirmation_supervisor')]
    spent = sum(r['wall_s'] for path in prior_ledgers for r in read(path))
    if spent+6000 >= 14400:
        raise ValueError('LGP budget cannot reserve both census process limits')
    jobs = []
    for name, opts, timeout in [('native', [], 3600), ('mixed', dict(feature_reuse='on', prefix_kv='on'), 2400)]:
        command = ['/home/stark/Tools/anaconda3/envs/safeauto/bin/python',str(source/'safeauto_layer_precision_worker.py'),
            '--out',str(out/name),'--spec',str(out/'spec.json'),'--options',json.dumps(opts),
            '--request-video','--warm-all','--layer-choices',str(out/(name+'_choices.json')),
            '--bnb-stream-bridge',str(out/'bnb_stream_bridge.so')]
        jobs.append(dict(name=name,command=command,cwd=str(ROOT),timeout_s=timeout,
            env=dict(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                     TOKENIZERS_PARALLELISM='false',LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib')))
    save(out/'jobs.json',jobs)
    files = [*source.glob('*.py'),out/'spec.json',out/'native_choices.json',out/'mixed_choices.json',
             out/'bnb_stream_bridge.so',out/'jobs.json',old_path,usage_path,proposal_path,numeric_spec_path,*prior_ledgers,
             Path(spec['conversation']),ROOT/'findings/streaming/safeauto_mixed_census_20261112/protocol_v2_ready.md',
             ROOT/'findings/streaming/safeauto_mixed_census_20261112/protocol_release_20261112.md']
    expected = {str(path):sha(path) for path in files}
    expected.update(upstream_python)
    expected.update({str(upstream/v):info['sha256'] for v,info in spec['video_files'].items() if info['sha256'] is not None})
    for name, info in old['weights'].items():
        path = Path(spec['model_path'])/name
        expected[str(path)] = info['sha256']
    frozen = dict(protocol='mixed-census-v2-20261112',status='prepared_not_run',population=population,
        population_size=456,candidate_choices=choices,baseline_options=[],candidate_options=jobs[1]['command'][jobs[1]['command'].index('--options')+1],
        event='either repeat: first two question tokens/pixels/RNG differ, or Speed/Course not uniquely parsed or abs difference >0.5',
        strict_event='any question token/pixel/RNG differs',seed_rule='3010 + request ID',
        repeated_requests_per_group=2,statistic='complete finite-population census; event count / 456',
        prior_lgp_spent_s=spent,lgp_budget_s=14400,remaining_lgp_budget_s=14400-spent,
        native_timeout_s=3600,mixed_timeout_s=2400,freeze_epoch=time.time(),sha256=expected,
        pending_files=pending_files,pending_preflight=True,
        vision_towers=towers,upstream_python_sha256=upstream_python,upstream_git=upstream_git,
        identity_provenance='weight/video hashes reused from prior freezes; full bytes verified after MindDrive finishes; new video hashes frozen in preflight.json before GPU launch',
        source_snapshot=str(source),launch='explicit run only after reviewed release, MindDrive completion and idle GPU',
        stop='native nonreproducible or identity/infrastructure failure stops; mixed quality events never truncate census')
    save(out/'frozen.json',frozen)
    return dict(status='prepared_not_run',population=456,prior_observed=418,prior_unobserved=38,
                prior_lgp_spent_s=spent,remaining_lgp_budget_s=14400-spent,files=len(expected),
                pending_preflight=True,new_video_hashes_pending=sum(v.get('kind')!='vision_tower' for v in pending_files.values()),
                tower_files_pending=len(tower_files),upstream_python_files=len(upstream_python))


def verify(out, allow_pending=False):
    frozen = read(out/'frozen.json')
    if 'upstream_git' in frozen:
        upstream=read(out/'spec.json')['upstream']
        actual=dict(head=subprocess.check_output(['git','-C',upstream,'rev-parse','HEAD'],text=True).strip(),
                    dirty=subprocess.check_output(['git','-C',upstream,'status','--porcelain'],text=True))
        if actual!=frozen['upstream_git']:
            raise ValueError('upstream git identity changed')
    for path, expected in frozen['sha256'].items():
        if sha(path) != expected:
            raise ValueError('frozen identity mismatch: '+path)
    preflight_path=out/'preflight.json'
    preflight=read(preflight_path) if preflight_path.exists() else None
    if preflight is None and not allow_pending:
        raise ValueError('complete input preflight required')
    observed={}
    for name, attrs in frozen.get('pending_files',{}).items():
        if 'resolved_path' in attrs and str(Path(name).resolve())!=attrs['resolved_path']:
            raise ValueError('vision tower symlink target changed: '+name)
        stat=Path(name).stat()
        if stat.st_size!=attrs['bytes'] or stat.st_mtime_ns!=attrs['mtime_ns']:
            raise ValueError('pending input changed since preparation: '+name)
        observed[name]=sha(name)
        if preflight is not None and observed[name]!=preflight['new_input_sha256'].get(name):
            raise ValueError('preflight input hash mismatch: '+name)
    if preflight is None:
        save(preflight_path,dict(verified_epoch=time.time(),freeze_sha256=sha(out/'frozen.json'),
            new_input_sha256=observed,verified_known_files=len(frozen['sha256']),all_verified=True))
    elif preflight['freeze_sha256']!=sha(out/'frozen.json'):
        raise ValueError('preflight freeze mismatch')
    return frozen


def inspect_identity(out, name, frozen):
    receipt = read(out/name/'layer_precision.json'); identity = read(out/name/'identity.json')
    expected = ['fp16']*32 if name == 'native' else frozen['candidate_choices']
    if receipt['layer_choices'] != expected or receipt['profile_role'] != 'unprofiled_timing':
        raise ValueError('wrong layer precision or instrumented run')
    if receipt['choices_sha256'] != sha(out/(name+'_choices.json')):
        raise ValueError('choices identity mismatch')
    for field, filename in [('worker_source_sha256','safeauto_toolbox_worker.py'),
                            ('wrapper_source_sha256','safeauto_layer_precision_worker.py')]:
        if receipt[field] != sha(out/'source'/filename):
            raise ValueError('executed worker identity mismatch')
    opts = [] if name == 'native' else json.loads(frozen['candidate_options'])
    if identity['options'] != opts:
        raise ValueError('executed reuse options differ')
    return identity


def analyze(out, execution_complete=False, save_output=True):
    frozen = verify(out); finished = read(out/'finished.json')
    if not (finished.get('execution_complete',False) if execution_complete else finished['all_ok']):
        raise ValueError('incomplete run cannot produce census results')
    ids = [row['id'] for row in frozen['population']]
    native, native_repeat = ledger(out/'native',ids)
    mixed, mixed_repeat = ledger(out/'mixed',ids)
    identities = [inspect_identity(out,name,frozen) for name in ('native','mixed')]
    if identities[0].keys() != identities[1].keys():
        raise ValueError('runtime identity fields differ')
    for key in identities[0]:
        if key not in ('options','load_s') and identities[0][key] != identities[1][key]:
            raise ValueError('paired runtime identity mismatch: '+key)
    if not all(native_repeat.values()):
        raise ValueError('native self replay failed')
    result = summarize_groups(frozen['population'],native,mixed,native_repeat,mixed_repeat)
    result.update(freeze_sha256=sha(out/'frozen.json'),records_sha256={name:sha(out/name/'records.json') for name in ('native','mixed')},
        census_wall_s=finished['wall_s'],total_lgp_spent_s=frozen['prior_lgp_spent_s']+finished['wall_s'])
    if save_output:
        save(out/'census.json',result)
    return result


def gpu_idle():
    result = subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    if result.stdout.strip():
        raise RuntimeError('GPU has active compute processes')


def execute(job, out, deadline):
    started=time.monotonic(); row=dict(name=job['name'],started_epoch=time.time());process=None
    try:
        with (out/(job['name']+'.log')).open('w') as log:
            process=subprocess.Popen(job['command'],cwd=job['cwd'],env=dict(os.environ,**job['env']),
                                     stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:
                save(out/'active.json',dict(name=job['name'],pid=process.pid,heartbeat_epoch=time.time()))
                if time.monotonic()-started>job['timeout_s'] or time.monotonic()>=deadline:
                    raise TimeoutError('registered process or campaign limit')
                time.sleep(1)
        row.update(returncode=process.returncode,status='ok' if process.returncode==0 else 'failed')
    except Exception as error:
        row.update(status='failed',error=repr(error))
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
        row['wall_s']=time.monotonic()-started
        (out/'active.json').unlink(missing_ok=True)
    return row


def run(out, minddrive_finished):
    if (out/'finished.json').exists():
        raise ValueError('census already ended; no automatic retry')
    started=time.monotonic();progress=[];stop=None;frozen=None;result=None
    try:
        if minddrive_finished is None or not minddrive_finished.is_file():
            raise RuntimeError('MindDrive pipeline_finished.json required')
        md=read(minddrive_finished)
        if 'all_ok' not in md or 'stages' not in md:
            raise ValueError('invalid MindDrive completion marker')
        gpu_idle()
        frozen=verify(out,allow_pending=True);deadline=started+frozen['remaining_lgp_budget_s']
        save(out/'launch.json',dict(minddrive_finished=str(minddrive_finished),minddrive_sha256=sha(minddrive_finished),
            minddrive_all_ok=md['all_ok'],freeze_sha256=sha(out/'frozen.json'),epoch=time.time()))
        ids=[row['id'] for row in frozen['population']]
        for job in read(out/'jobs.json'):
            if time.monotonic()+job['timeout_s']+15>deadline:
                raise RuntimeError('remaining LGP budget smaller than process timeout and cleanup reserve')
            if shutil.disk_usage(out).free<25*2**30:
                raise RuntimeError('disk reserve below 25GiB')
            gpu_idle()
            row=execute(job,out,deadline);progress.append(row);save(out/'progress.json',progress)
            if row['status']!='ok':
                raise RuntimeError('worker failed: '+job['name'])
            inspect_identity(out,job['name'],frozen)
            rows,repeated=ledger(out/job['name'],ids)
            if job['name']=='native':
                save(out/'native_replay.json',dict(groups=len(repeated),all_exact=all(repeated.values()),groups_exact=repeated))
                if not all(repeated.values()):
                    raise RuntimeError('native self replay failed; mixed job not launched')
        save(out/'finished.json',dict(all_ok=False,execution_complete=True,phase='final_verification',
            stopped=None,records=progress,wall_s=time.monotonic()-started,scheduled=2))
        result=analyze(out,execution_complete=True,save_output=False)
        if time.monotonic()>deadline:
            raise RuntimeError('LGP budget exhausted during final verification/analysis')
    except Exception as error:
        stop=repr(error)
    finished=dict(all_ok=stop is None and len(progress)==2 and result is not None,
                  execution_complete=len(progress)==2 and all(r['status']=='ok' for r in progress),
                  phase='finished',stopped=stop,records=progress,wall_s=time.monotonic()-started,scheduled=2)
    if frozen is not None:
        finished['total_lgp_spent_s']=frozen['prior_lgp_spent_s']+finished['wall_s']
    save(out/'finished.json',finished)
    print(json.dumps(finished),flush=True)
    if not finished['all_ok']:
        raise RuntimeError(stop)
    result.update(census_wall_s=finished['wall_s'],total_lgp_spent_s=finished['total_lgp_spent_s'])
    save(out/'census.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['prepare','run','analyze'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--campaign',type=Path,default=ROOT/'runs/streaming/layer_precision_profile_20261112')
    parser.add_argument('--minddrive-finished',type=Path)
    args=parser.parse_args();out=args.out.resolve()
    if args.phase=='prepare':result=prepare(out,args.campaign.resolve())
    elif args.phase=='run':result=run(out,args.minddrive_finished)
    else:result=analyze(out)
    print(json.dumps({k:v for k,v in result.items() if k!='groups'},indent=2))


if __name__=='__main__':main()
