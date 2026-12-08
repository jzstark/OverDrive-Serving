"""G4: freeze automatic selections, confirm timing, certify a reserved finite pool."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import time

from finite_population_certificate import upper_count
from g0_full_space import identity,native_start
from g3_full_space_oracle import ProcessOracle
from g3_search_campaign import verify_worker
from safeauto_mixed_census import read,sha
from toolbox_supervisor import save

POOL_SHA='8d97d461f78fd490f7a3b20f79cc6b43659f50c148779eff29403387ebb3a7ab'
SAMPLE_SEED=12568622458616934799
METHODS=('overdrive','coordinate_forward','random','smac')
EXECUTION_S=8*3600
WAIT_S=72*3600
DRAWS=239


def group(video):
    return Path(video).stem.rsplit('_',1)[0]


def certificate(population,draws,events,candidates):
    if not 1<=candidates<=4:raise ValueError('one to four frozen candidates required')
    upper=upper_count(population,draws,events,.05/candidates)
    return dict(population=population,draws=draws,events=events,candidate_count=candidates,
        beta_total=.05,beta_per_candidate=.05/candidates,upper_count=upper,upper_rate=upper/population,
        accepted={str(alpha):upper/population<=alpha for alpha in (.01,.025,.05)})


def apply_runtime(manifest):
    from driver_runtime import runtime_environment,verify_runtime
    path=Path(manifest)
    if not path.is_absolute():raise ValueError('runtime manifest must be absolute')
    verify_runtime(path)
    os.environ.update(runtime_environment(path))


def prepare(out,campaign,recovery,protocol,data,runtime_manifest=None):
    began=time.monotonic()
    if runtime_manifest is not None:apply_runtime(runtime_manifest)
    out.mkdir(parents=True,exist_ok=False)
    controller=out/'controller';controller.mkdir()
    for p in Path(__file__).resolve().parent.glob('*.py'):shutil.copy2(p,controller/p.name)
    shutil.copy2(protocol,out/'protocol.md')
    original=read(campaign/'frozen.json')
    pool=data/'certification_pool.json'
    if sha(pool)!=POOL_SHA:raise ValueError('reserved pool changed')
    files=list(controller.glob('*.py'))+[out/'protocol.md',pool,data/'sampling_protocol.json',
        data/'exposure_ledger.json',data/'sensitivity_development_proposal.json',campaign/'frozen.json',
        Path(original['worker'])/'frozen.json']
    files += [Path(p) for p in original['artifacts'].values()]
    files += [Path(original['artifacts']['tileops_rms_ptx']).with_name(n) for n in ('rms.ptx','rms_small.ptx')]
    if (recovery/'frozen.json').exists():files.append(recovery/'frozen.json')
    if runtime_manifest is not None:files.append(runtime_manifest)
    # Do not hash model bytes or read G3 outcome/held-out output while G3 is running.
    save(out/'frozen.json',dict(runtime_manifest=str(runtime_manifest) if runtime_manifest else None,campaign=str(campaign),recovery=str(recovery),data=str(data),
        worker=original['worker'],worker_python=original['worker_python'],artifacts=original['artifacts'],
        controller_python=original['controller_python'],pool_sha256=POOL_SHA,sampling_seed=SAMPLE_SEED,
        draws=DRAWS,execution_seconds=EXECUTION_S,wait_seconds=WAIT_S,reserve_bytes=25*2**30,
        timing_blocks=3,timing_timeout_s=600,certificate_timeout_s=3600,
        source_sha256={str(p):sha(p) for p in files},
        prepare_s=time.monotonic()-began,prepared_epoch=time.time()))


def verify(out,authorization=True):
    frozen=read(out/'frozen.json')
    if authorization:
        auth=read(out/'authorization.json')
        if auth.get('approved') is not True or auth.get('freeze_sha256')!=sha(out/'frozen.json'):
            raise ValueError('G4 matching root review authorization required')
    for path,digest in frozen['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('G4 source identity changed: '+path)
    if frozen.get('runtime_manifest'):apply_runtime(frozen['runtime_manifest'])
    return frozen


def select_candidates(result_paths):
    unique={};methods={}
    for method,path in result_paths.items():
        result=read(path)
        if result.get('status')!='complete':raise ValueError('search result incomplete: '+method)
        row=result.get('selected')
        if not isinstance(row,dict) or not row.get('qualified'):
            methods[method]=dict(status='no_qualified_selection',result=str(path));continue
        if not isinstance(row.get('candidate'),dict) or not math.isfinite(row.get('loss',float('nan'))):
            raise ValueError('malformed selected result: '+method)
        key=identity(row['candidate'])
        unique.setdefault(key,dict(key=key,candidate=row['candidate'],methods=[],selections=[]))
        unique[key]['methods'].append(method)
        unique[key]['selections'].append(dict(method=method,source=str(path),source_sha256=sha(path),row=row,
            search_origin=dict(observation_id=row.get('observation_id'),output=row.get('output'),
                raw_key=row.get('raw_key',row.get('key')),canonical_key=row.get('canonical_key'))))
        methods[method]=dict(status='frozen',candidate_key=key,result=str(path))
    if not unique:raise ValueError('no qualified automatic selections')
    return dict(candidates=list(unique.values()),methods=methods,K=len(unique))


def recent_specs(root,exclude):
    """Read spec metadata only for bindings with evidence of actual worker launch."""
    result={}
    for base,dirs,files in os.walk(root):
        dirs[:]=[d for d in dirs if d not in ('source','controller','__pycache__') and not d.startswith('source_')]
        if Path(base).resolve().is_relative_to(exclude):dirs[:]=[];continue
        for name in files:
            path=Path(base)/name
            if not name.endswith('.binding.json'):continue
            receipt=path.with_name(name[:-len('.binding.json')]+'.receipt.json')
            if not receipt.exists():continue
            launch=read(receipt)
            if not any(launch.get(k) is not None for k in ('worker_start_epoch','worker_pid','returncode')) and not launch.get('output'):
                continue
            # Older oracles lack launch metadata: a completed output marker proves execution.
            if not launch.get('worker_start_epoch') and launch.get('returncode') is None and not (Path(launch.get('output',''))/'complete.json').exists():continue
            command=read(path).get('command') or []
            if '--spec' not in command:continue
            spec=Path(command[command.index('--spec')+1])
            data=read(spec)
            if 'sample_ids' in data and 'bddx' in str(data.get('conversation','')):
                result[str(spec)]=dict(path=str(spec),sha256=sha(spec),conversation=data['conversation'],
                    sample_ids=data['sample_ids'],execution_evidence=str(receipt),execution_evidence_sha256=sha(receipt))
    return list(result.values())


def recent_retrieval(root,known,exclude):
    records=[]
    for base,dirs,files in os.walk(root):
        dirs[:]=[d for d in dirs if d not in ('source','controller','__pycache__') and not d.startswith('source_')]
        if Path(base).resolve().is_relative_to(exclude):dirs[:]=[];continue
        for name in files:
            path=Path(base)/name
            if not name.startswith('events') or path.suffix!='.jsonl' or 'safeauto' not in str(path).lower() or str(path) in known:continue
            ids=set()
            with path.open() as stream:
                for line in stream:
                    if '"topk"' not in line:continue
                    value=json.loads(line)
                    ids.update(str(r['id']) for r in value.get('payload',{}).get('topk',[]) if isinstance(r,dict) and 'id' in r)
            records.append(dict(path=str(path),sha256=sha(path),sample_ids=sorted(ids)))
    return records


def exposure_check(pool,spec,exposure,additional=(),retrieval=()):
    """Recheck reserved identities against audited inputs and actual search inputs; no answers read."""
    conversation=read(Path(pool['conversation']));byid={str(r['id']):r for r in conversation}
    reserved={e['group'] for e in pool['entries']}
    if len(reserved)!=360 or len({e['id'] for e in pool['entries']})!=360:
        raise ValueError('pool target groups/IDs are not unique')
    if sha(pool['conversation'])!=pool['conversation_sha256']:raise ValueError('RAG conversation changed')
    exposed=set();sources=[]
    for path in exposure.get('source_sha256',{}):
        source=Path(path)
        if source.name=='conversation_bddx_eval_rag_top2.json':
            exposed.update(group(v) for row in read(source) for v in row['video'])
        elif source.name=='frozen.json':
            original=read(source)
            exposed.update(group(v) for row in original.get('pool',[]) for v in row['videos'])
    cache={}
    for entry in list(exposure['specs'])+list(additional):
        conv=Path(entry['conversation'])
        if str(conv) not in cache:cache[str(conv)]={str(r['id']):r for r in read(conv)}
        index=cache[str(conv)]
        for sid in map(str,entry['sample_ids']):
            if sid not in index:raise ValueError('unknown historical target '+sid)
            exposed.update(group(v) for v in index[sid]['video'])
        sources.append(entry['path'])
    for entry in list(exposure['retrieval_events'])+list(retrieval):
        for sid in entry['sample_ids']:exposed.add(group(byid[str(sid)]['video'][-1]))
    if exposure['unresolved']:raise ValueError('unresolved historical exposure')
    for sid in spec['sample_ids']:exposed.update(group(v) for v in byid[str(sid)]['video'])
    overlap=sorted(reserved & exposed)
    if overlap:raise ValueError('reserved targets overlap development: '+repr(overlap))
    for e in pool['entries']:
        if byid[e['id']]['video']!=e['videos'] or group(e['videos'][-1])!=e['group']:
            raise ValueError('pool request no longer matches source')
    return dict(status='passed',reserved_groups=360,development_input_groups=len(exposed),
        historical_spec_sources=sources,old_exposure_ledger_complete=not exposure['unresolved'])


def result_paths(campaign,recovery):
    paths={}
    for method in METHODS:
        recovered=recovery/method/'finished.json'
        if recovered.exists():
            result=read(recovered)
            if result.get('status')=='complete':paths[method]=recovered;continue
            if result.get('status') not in ('not_required',):
                raise ValueError('recovered method is not complete: '+method)
        original=campaign/method/'finished.json'
        if read(original).get('status')!='complete':raise ValueError('original method is not complete: '+method)
        paths[method]=original
    return paths


def materialize(out,frozen):
    campaign=Path(frozen['campaign']);recovery=Path(frozen['recovery'])
    paths=result_paths(campaign,recovery)
    selected=select_candidates(paths)
    # Freeze the family before drawing or inspecting any certification targets' model outputs.
    save(out/'candidate_family.json',selected)
    pool=read(Path(frozen['data'])/'certification_pool.json')
    spec=read(Path(frozen['worker'])/'spec.json')
    previous=read(Path(frozen['data'])/'exposure_ledger.json')
    for path,digest in previous['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('exposure source changed: '+path)
    additional=recent_specs(campaign.parents[1],out)
    retrieval=recent_retrieval(campaign.parents[1],set(previous['event_files_scanned']),out)
    audit=exposure_check(pool,spec,previous,additional,retrieval)
    audit['current_spec_identities']=additional
    audit['new_retrieval_identities']=retrieval
    audit['cutoff_epoch']=time.time()
    save(out/'exposure_check.json',audit)
    entries=sorted(pool['entries'],key=lambda e:e['group'])
    sampled=random.Random(frozen['sampling_seed']).sample(entries,frozen['draws'])
    save(out/'sample.json',dict(seed=frozen['sampling_seed'],pool_sha256=POOL_SHA,
        candidate_family_sha256=sha(out/'candidate_family.json'),entries=sampled,
        K=selected['K'],n=frozen['draws'],zero_event_certificate=certificate(360,frozen['draws'],0,selected['K'])))
    cert_spec=deepcopy(spec);cert_spec['sample_ids']=[r['id'] for r in sampled]
    cert_spec['source']='G4 frozen random sample of reserved 360 target groups'
    video_paths={str(Path(spec['upstream'])/v) for row in sampled for v in row['videos']}
    hashes={path:sha(path) for path in sorted(video_paths)}
    cert_spec['video_files']={str(Path(path).relative_to(spec['upstream'])):
        dict(bytes=Path(path).stat().st_size,sha256=digest) for path,digest in hashes.items()}
    save(out/'certificate_spec.json',cert_spec)
    ordered=[]
    for block in range(frozen['timing_blocks']):
        keys=[c['key'] for c in selected['candidates']]
        random.Random(SAMPLE_SEED+block).shuffle(keys);ordered.append(keys)
    save(out/'execution_identity.json',dict(candidate_family_sha256=sha(out/'candidate_family.json'),
        sample_sha256=sha(out/'sample.json'),certificate_spec_sha256=sha(out/'certificate_spec.json'),
        video_sha256=hashes,timing_order=ordered,source_results={str(p):sha(p) for p in paths.values()}))
    return selected,ordered


def classify(row,native=False):
    if row['status']!='ok':return 'infrastructure_failure' if native or row['status']=='infrastructure_failure' else 'execution_failed'
    if not row.get('replay') or not all(row['replay'].values()):return 'reproducibility_failed'
    return 'qualified' if row['qualified'] else 'quality_failed'


def timing_summary(records,keys):
    result={}
    for key in keys:
        ratios=[];costs=[];statuses=[]
        for block in range(3):
            native=next((r for r in records if r['stage']==f'timing_{block}' and r['key']=='native' and r['gate']!='infrastructure_failure'),None)
            child=next((r for r in records if r['stage']==f'timing_{block}' and r['key']==key and r['gate']!='infrastructure_failure'),None)
            if child:
                statuses.append(child['gate']);costs.append(child['result'].get('loss'))
                if native and child['result'].get('loss') is not None and native['result'].get('loss'):
                    ratios.append(child['result']['loss']/native['result']['loss'])
        result[key]=dict(blocks=len(statuses),statuses=statuses,latency_ms=costs,paired_ratios=ratios,
            median_ratio=statistics.median(ratios) if ratios else None,
            min_ratio=min(ratios) if ratios else None,max_ratio=max(ratios) if ratios else None)
    return result


def execute(out,frozen,selected,orders,started,prior_records=()):
    records=deepcopy(list(prior_records));certificates={};keys={c['key']:c for c in selected['candidates']}
    deadline=started+frozen['execution_seconds']-frozen['prepare_s']
    def call(oracle,stage,key,candidate,native=False):
        previous=[r for r in records if r['stage']==stage and r['key']==key and r['gate']!='infrastructure_failure']
        if len(previous)>1:raise ValueError('duplicate completed G4 measurement')
        if previous:
            saved=previous[0]
            if native:
                if saved['gate']!='qualified':raise ValueError('cannot resume failed native gate')
                from safeauto_mixed_census import ledger
                oracle.reference,replayed=ledger(Path(saved['result']['output']),oracle.ids)
                if not all(replayed.values()):raise ValueError('paid native no longer self-replays')
            return saved['result'],saved['gate']
        if time.monotonic()>=deadline:raise TimeoutError('G4 execution budget')
        save(out/'active.json',dict(stage=stage,key=key,heartbeat_epoch=time.time(),started_epoch=time.time()))
        row=oracle(candidate,deadline-time.monotonic());gate=classify(row,native)
        records.append(dict(stage=stage,key=key,gate=gate,result=row))
        save(out/'observations.json',records)
        if gate=='infrastructure_failure' or (native and gate!='qualified'):
            raise RuntimeError(f'{stage}/{key}: {gate}: {row.get("reason")}')
        return row,gate
    def oracle(stage,spec,timeout):
        return ProcessOracle(root=out/stage,spec=spec,source_dir=Path(frozen['worker'])/'source',
            python=frozen['worker_python'],job_timeout_s=timeout,reserve_bytes=frozen['reserve_bytes'],artifacts=frozen['artifacts'])
    for block,order in enumerate(orders):
        stage=f'timing_{block}';runner=oracle(stage,Path(frozen['worker'])/'spec.json',frozen['timing_timeout_s'])
        call(runner,stage,'native',native_start(),True)
        for key in order:call(runner,stage,key,keys[key]['candidate'])
        save(out/'timing_summary.json',timing_summary(records,keys))
    runner=oracle('certification',out/'certificate_spec.json',frozen['certificate_timeout_s'])
    call(runner,'certification','native',native_start(),True)
    for key,candidate in keys.items():
        row,gate=call(runner,'certification',key,candidate['candidate'])
        result=dict(status=gate,methods=candidate['methods'],strict_replay=row.get('replay'))
        if gate in ('qualified','quality_failed'):
            events=set(map(str,row['event_ids']));expected=set(read(out/'certificate_spec.json')['sample_ids'])
            if not events<=expected:raise ValueError('certificate events outside frozen sample')
            result.update(certificate(360,frozen['draws'],len(events),selected['K']))
            result['event_sample_ids']=sorted(events)
        certificates[key]=result;save(out/'certificates.json',certificates)
    timing=timing_summary(records,keys)
    delivery={}
    for key,candidate in keys.items():
        confirmed=timing[key]['blocks']==3 and all(g=='qualified' for g in timing[key]['statuses'])
        cert=certificates[key]
        delivery[key]=dict(methods=candidate['methods'],timing_confirmed=confirmed,
            accepted={a:confirmed and cert.get('accepted',{}).get(a,False) for a in ('0.01','0.025','0.05')})
    save(out/'delivery.json',delivery)
    return records,certificates


def run(out):
    if (out/'finished.json').exists():raise ValueError('G4 already finished; use a new registered directory')
    began=time.monotonic();executed=None;wait_s=0.;status='stopped';reason=None;frozen={}
    try:
        frozen=verify(out);campaign=Path(frozen['campaign']);recovery=Path(frozen['recovery'])
        while not all((p/'finished.json').exists() for p in (campaign,recovery)):
            wait_s=time.monotonic()-began
            if wait_s>=frozen['wait_seconds']:raise TimeoutError('G3 wait limit')
            save(out/'active.json',dict(stage='waiting_search_and_recovery',heartbeat_epoch=time.time()))
            time.sleep(10)
        wait_s=time.monotonic()-began
        for p in (campaign,recovery):
            completion=read(p/'finished.json')
            if completion.get('status') not in ('complete','completed'):raise ValueError('upstream did not complete: '+str(p))
            if (p/'active.json').exists():raise ValueError('upstream active marker remains: '+str(p))
        executed=time.monotonic();verify_worker(Path(frozen['worker']))
        selected,orders=materialize(out,frozen)
        execute(out,frozen,selected,orders,executed)
        status='complete'
    except Exception as exc:reason=repr(exc)
    finally:
        records=read(out/'observations.json') if (out/'observations.json').exists() else []
        wall_s=(time.monotonic()-executed if executed is not None else 0.)+frozen.get('prepare_s',0.)
        save(out/'finished.json',dict(status=status,reason=reason,wait_s=wait_s,execution_wall_s=wall_s,
            process_cost_s=sum(r['result']['cost_s'] for r in records),finished_epoch=time.time()))
        (out/'active.json').unlink(missing_ok=True)
        write_report(out,status,reason,wall_s,records)


def write_report(out,status,reason,wall_s,records):
    lines=['# G4 delivery confirmation and finite-pool certificate','',f'Status: {status}.',
        f'Reason: {reason}.',f'Execution: {wall_s:.1f}s; paid processes: {len(records)}.','']
    if (out/'candidate_family.json').exists():
        family=read(out/'candidate_family.json')
        timing=read(out/'timing_summary.json') if (out/'timing_summary.json').exists() else {}
        certs=read(out/'certificates.json') if (out/'certificates.json').exists() else {}
        delivery=read(out/'delivery.json') if (out/'delivery.json').exists() else {}
        lines+=['| Method | Frozen candidate | Median paired latency ratio | Events / draws | Upper pool risk | Delivery 1% / 2.5% / 5% |',
                '|---|---|---:|---:|---:|---|']
        for method,record in family['methods'].items():
            key=record.get('candidate_key');t=timing.get(key,{});c=certs.get(key,{});d=delivery.get(key,{})
            ratio=t.get('median_ratio');upper=c.get('upper_rate')
            lines.append('| '+ ' | '.join([method,key[:12] if key else record['status'],
                f'{ratio:.3f}' if ratio is not None else 'unavailable',
                f"{c['events']} / {c['draws']}" if 'events' in c else c.get('status','unavailable'),
                f'{100*upper:.3f}%' if upper is not None else 'unavailable',
                ' / '.join('pass' if d.get('accepted',{}).get(a) else 'not qualified' for a in ('0.01','0.025','0.05'))])+' |')
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def interrupted(signum,frame):raise RuntimeError('G4 interrupted by signal '+str(signum))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--campaign',type=Path)
    parser.add_argument('--recovery',type=Path)
    parser.add_argument('--protocol',type=Path,default=Path('findings/streaming/g4_delivery_20261113/protocol.md'))
    parser.add_argument('--runtime-manifest',type=Path)
    parser.add_argument('--data',type=Path,default=Path('findings/streaming/g0_data_20261113'))
    args=parser.parse_args();signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    if args.action=='prepare':prepare(args.out.resolve(),args.campaign.resolve(),args.recovery.resolve(),args.protocol.resolve(),args.data.resolve(),args.runtime_manifest.resolve() if args.runtime_manifest else None)
    else:run(args.out.resolve())
