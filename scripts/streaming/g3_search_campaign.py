"""Frozen, serial G3 campaign. Prepare is CPU-only; run requires signed review receipt."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

from toolbox_supervisor import save

SEED = 2026111303
METHOD_SECONDS = 14 * 3600
TOTAL_SECONDS = 60 * 3600
WAIT_SECONDS = 5 * 3600
QUERIES = 200


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): h.update(block)
    return h.hexdigest()


def verify_worker(root):
    frozen = read(root/'frozen.json')
    for section in ('source_sha256', 'inputs_sha256', 'video_sha256',
                    'conversation_sha256', 'upstream_python_sha256'):
        for path, digest in frozen[section].items():
            if sha(path) != digest: raise ValueError('worker identity changed: '+path)
    for path, info in frozen['model_stats'].items():
        p = Path(path); stat = p.stat()
        if (stat.st_size, stat.st_mtime_ns, str(p.resolve())) != (info['bytes'], info['mtime_ns'], info['resolved']):
            raise ValueError('model identity changed: '+path)
        if info.get('sha256') and sha(p) != info['sha256']: raise ValueError('model hash changed: '+path)


def prepare(out, g2, worker, protocol, worker_python, controller_python):
    began = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    controller = out/'controller'; controller.mkdir()
    for path in Path(__file__).resolve().parent.glob('*.py'): shutil.copy2(path, controller/path.name)
    shutil.copy2(protocol, out/'protocol.md')
    from g0_full_space import declaration
    save(out/'space.json', declaration())
    artifacts = {
        'bnb_stream_bridge': 'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so',
        'prefetch_ptx': 'runs/streaming/tile_extended_20261102/prefetch.ptx',
        'tileops_rms_ptx': 'runs/streaming/tileops_direct_20261102/rms_rows.ptx'}
    artifacts = {key: str(Path(path).resolve()) for key,path in artifacts.items()}
    files = list(controller.glob('*.py')) + [out/'protocol.md', out/'space.json',
        worker/'frozen.json', g2/'frozen.json', Path(worker_python), Path(controller_python)]
    files += [Path(path) for path in artifacts.values()]
    files += [Path(artifacts['tileops_rms_ptx']).with_name(name) for name in ('rms.ptx','rms_small.ptx')]
    order = ['coordinate_forward','smac','random']; random.Random(SEED).shuffle(order)
    save(out/'frozen.json', dict(g2=str(g2), worker=str(worker), artifacts=artifacts,
        worker_python=worker_python, controller_python=controller_python,
        order=['overdrive']+order, seed=SEED, queries=QUERIES, method_seconds=METHOD_SECONDS,
        wait_seconds=WAIT_SECONDS, total_seconds=TOTAL_SECONDS, job_seconds=600,
        reserve_bytes=25*2**30, packages={name:version(name) for name in ('smac','ConfigSpace','numpy','scikit-learn')}, source_sha256={str(path):sha(path) for path in files},
        preparation_s=time.monotonic()-began, prepared_epoch=time.time()))


def verify(out, authorization=True, worker_bytes=True):
    frozen = read(out/'frozen.json')
    if authorization:
        auth = read(out/'authorization.json')
        if auth.get('approved') is not True or auth.get('freeze_sha256') != sha(out/'frozen.json'):
            raise ValueError('missing matching root review authorization')
    for name,expected in frozen['packages'].items():
        if version(name)!=expected:raise ValueError('controller package version changed: '+name)
    for path,digest in frozen['source_sha256'].items():
        if sha(path) != digest: raise ValueError('campaign identity changed: '+path)
    if worker_bytes:verify_worker(Path(frozen['worker']))
    return frozen


def acquisition(g2):
    finished = read(g2/'finished.json')
    if finished['status'] != 'complete': raise ValueError('G2 incomplete: '+str(finished.get('reason')))
    observations = read(g2/'observations.json')
    if len(observations) != 77 or len({r['observation_id'] for r in observations}) != 77:
        raise ValueError('G2 must contain 77 distinct paid observations')
    selection = read(g2/'selection.json')
    if selection.get('parent_confirmation_status') != 'qualified': raise ValueError('selected parent not qualified')
    debt = float(finished['wall_s']); process = sum(r['cost_s'] for r in observations)
    if not math.isfinite(debt) or debt < process: raise ValueError('G2 wall cost below process cost')
    return observations, selection['selected_parent_id'], debt


def curve(rows, initial_overhead=0.):
    paid = initial_overhead; incumbent = None; result = []
    for index,row in enumerate(rows,1):
        paid += row['cost_s']
        if row.get('qualified') and (incumbent is None or row['loss'] < incumbent['loss']): incumbent = row
        result.append(dict(query=index, cost_s=row.get('campaign_cost_s',paid),
            best_loss=incumbent['loss'] if incumbent else None,
            selected_observation_id=incumbent.get('observation_id',incumbent.get('key')) if incumbent else None))
    return result


def method(out, name):
    start = time.monotonic(); frozen = read(out/'frozen.json')
    auth=read(out/'authorization.json')
    if auth.get('approved') is not True or auth.get('freeze_sha256')!=sha(out/'frozen.json'):
        raise ValueError('method lacks matching root review authorization')
    for path,digest in read(out/'acquisition_identity.json').items():
        if sha(path)!=digest:raise ValueError('acquisition identity changed: '+path)
    folder = out/name; folder.mkdir(exist_ok=False)
    from g3_full_space_oracle import ProcessOracle
    from g0_full_space import identity
    oracle = ProcessOracle(root=folder/'oracle', spec=Path(frozen['worker'])/'spec.json',
        source_dir=Path(frozen['worker'])/'source', python=frozen['worker_python'],
        job_timeout_s=frozen['job_seconds'], reserve_bytes=frozen['reserve_bytes'], artifacts=frozen['artifacts'])
    debt = acquisition(Path(frozen['g2']))[2] if name=='overdrive' else 0.
    rows = []; oracle_wall = 0.; policy = None
    def call(candidate, remaining):
        nonlocal oracle_wall
        actual_remaining = frozen['method_seconds']-debt-(time.monotonic()-start)
        if actual_remaining <= 0:
            # No paid objective has begun; the policy's next check will stop.
            raise TimeoutError('method wall budget exhausted')
        pending = dict(candidate=candidate, started_epoch=time.time(), query=len(rows)+1)
        save(folder/'pending.json', pending)
        before = time.monotonic()
        row = oracle(candidate, min(remaining, actual_remaining))
        oracle_wall += time.monotonic()-before
        row.update(raw_key=identity(candidate), canonical_key=identity(candidate),
                   observation_id=f'g3_{name}_{oracle.index:04d}',
                   campaign_cost_s=debt+time.monotonic()-start)
        rows.append(row); save(folder/'paid.json', rows)
        (folder/'pending.json').unlink(missing_ok=True)
        return row
    try:
        if name == 'overdrive':
            from g0_quality_policy import QualityPolicy, adapt_g2
            from safeauto_mixed_census import ledger
            g2=Path(frozen['g2']); imported,selected,debt=acquisition(g2)
            oracle.reference,repeated=ledger(Path(frozen['worker'])/'native',oracle.ids)
            if not all(repeated.values()): raise ValueError('paid native no longer self-replays')
            overhead=debt-sum(r['cost_s'] for r in imported)
            policy=QualityPolicy(**adapt_g2(imported,read(g2/'parent_corrected_costs.json'),selected_parent_id=selected,native_anchor_id='native'),
                seed=frozen['seed'],query_budget=frozen['queries'],cost_budget_s=frozen['method_seconds'],
                preparation_cost_s=overhead)
            save(folder/'policy.json',policy.receipt())
            save(folder/'curve.json',curve(imported,overhead))
            while True:
                # Policy rule CPU is already in paid_s; charge remaining controller wall once.
                policy.preparation_cost_s=overhead+max(0.,time.monotonic()-start-oracle_wall-policy.rule_cpu_s)
                proposal=policy.propose()
                if proposal is None: break
                save(folder/'proposal.json',proposal)
                row=call(proposal['candidate'],proposal['remaining_s'])
                row.update(context=proposal['context'],event_sample_ids=row.get('event_ids'),
                           raw_candidate=proposal['raw_candidate'],raw_key=proposal['raw_key'],
                           canonical_key=proposal['canonical_key'])
                policy.observe(proposal,row)
                save(folder/'policy.json',policy.receipt());save(folder/'paid.json',rows)
                save(folder/'curve.json',curve(imported+rows,overhead))
            result=policy.receipt(); result['selected']=result['incumbent']
        else:
            from g0_full_space_baselines import run
            def record(row):
                save(folder/'curve.json',curve(rows))
            result=run(name,call,queries=frozen['queries'],seconds=frozen['method_seconds'],
                seed=frozen['seed'],out=folder/'smac',on_record=record)
            selected=next((r for r in result['trace'] if r['key']==result['selected']),None)
            result['selected']=selected
        failed=result.get('stop_reason') in ('infrastructure_failure','native_anchor_failed')
        result.update(status='stopped' if failed else 'complete',method=name,acquisition_s=debt,
            total_cost_s=debt+time.monotonic()-start, new_oracle_s=sum(r['cost_s'] for r in rows),
            new_controller_s=max(0.,time.monotonic()-start-oracle_wall))
    except Exception as exc:
        result=dict(status='stopped',method=name,reason=repr(exc),acquisition_s=debt,
            total_cost_s=debt+time.monotonic()-start,paid_observations=rows,
            policy=policy.receipt() if policy else None)
    save(folder/'finished.json',result)


def cleanup_owned(folder, process):
    """Worker starts a separate session; kill it as well as its controller."""
    from g3_full_space_oracle import cleanup_group
    try: os.killpg(process.pid, signal.SIGSTOP)
    except ProcessLookupError: pass
    active=folder/'oracle'/'active.json'
    if active.exists():
        info=read(active); pid=int(info['pid'])
        try:
            command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            if str(folder/'oracle') not in command: raise RuntimeError('active PID is not owned by this method')
            os.killpg(pid,signal.SIGTERM); time.sleep(.2)
            try: os.killpg(pid,signal.SIGKILL)
            except ProcessLookupError: pass
        except (FileNotFoundError,ProcessLookupError): pass
    # Kill a stopped controller before it can launch another worker.
    try: os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError: pass
    cleanup_group(process)
    active.unlink(missing_ok=True)


def interrupted_rows(folder):
    paid=read(folder/'paid.json') if (folder/'paid.json').exists() else []
    pending=read(folder/'pending.json') if (folder/'pending.json').exists() else None
    if pending and pending['query']>len(paid):
        paid.append(dict(**pending,status='infrastructure_failure',qualified=False,loss=None,
            cost_s=max(0.,time.time()-pending['started_epoch']),reason='supervisor interruption'))
    return paid


def run(out):
    start=time.monotonic(); results=[]; status='stopped'; reason=None
    wait_s=0.;method_wall_s=0.;frozen={}
    try:
        frozen=verify(out,worker_bytes=False); g2=Path(frozen['g2']); wait=time.monotonic()
        while not (g2/'finished.json').exists():
            wait_s=time.monotonic()-wait
            if wait_s >= frozen['wait_seconds']: raise TimeoutError('G2 wait limit')
            save(out/'active.json',dict(stage='waiting_g2',heartbeat_epoch=time.time()))
            time.sleep(10)
        wait_s=time.monotonic()-wait
        acquisition(g2)
        acquisition_paths=[g2/n for n in ('finished.json','observations.json','selection.json','parent_corrected_costs.json')]
        acquisition_paths += list((Path(frozen['worker'])/'native').glob('*.json'))
        acquisition_identity={str(p):sha(p) for p in acquisition_paths}
        save(out/'acquisition_identity.json',acquisition_identity)
        for name in frozen['order']:
            verify(out)
            for path,digest in acquisition_identity.items():
                if sha(path)!=digest:raise ValueError('acquisition identity changed: '+path)
            if shutil.disk_usage(out).free < frozen['reserve_bytes']: raise RuntimeError('disk reserve')
            debt=acquisition(g2)[2] if name=='overdrive' else 0.
            allowance=min(frozen['method_seconds']-debt,frozen['total_seconds']-(time.monotonic()-start))
            if allowance <= 0: raise TimeoutError('campaign budget')
            began=time.monotonic(); folder=out/name
            command=[frozen['controller_python'],str(out/'controller'/'g3_search_campaign.py'),
                     'method','--out',str(out),'--name',name]
            process=None;method_error=None
            try:
                with (out/(name+'.log')).open('w') as log:
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1'))
                    while process.poll() is None:
                        save(out/'active.json',dict(stage=name,pid=process.pid,heartbeat_epoch=time.time()))
                        if time.monotonic()-began >= allowance: break
                        time.sleep(2)
            except Exception as exc:
                method_error=repr(exc)
            finally:
                if process is not None: cleanup_owned(folder,process)
            if not (folder/'finished.json').exists():
                folder.mkdir(exist_ok=True)
                paid=interrupted_rows(folder)
                save(folder/'finished.json',dict(status='stopped',reason=method_error or 'controller exit or wall deadline',
                    method=name,paid_observations=paid,total_cost_s=debt+time.monotonic()-began))
            method_wall_s+=time.monotonic()-began
            results.append(dict(read(folder/'finished.json'), method=name, result=str(folder/'finished.json')))
            save(out/'progress.json',results)
            if method_error and 'interrupted by signal' in method_error:raise RuntimeError(method_error)
        status='complete'
    except Exception as exc: reason=repr(exc)
    finally:
        save(out/'finished.json',dict(status=status,reason=reason,methods=results,
             wall_s=time.monotonic()-start,finished_epoch=time.time(),wait_s=wait_s,
             campaign_shared_s=frozen.get('preparation_s',0.)+max(0.,time.monotonic()-start-wait_s-method_wall_s)))
        (out/'active.json').unlink(missing_ok=True)
        lines=['# G3 full-space search',f'Campaign status: {status}.',f'Reason: {reason}.','',
               '| Method | Status | Paid seconds |','|---|---|---:|']
        lines += [f"| {r['method']} | {r['status']} | {r.get('total_cost_s',0):.1f} |" for r in results]
        (out/'report.md').write_text('\n'.join(lines)+'\n')


def interrupted(signum, frame):
    raise RuntimeError(f'campaign interrupted by signal {signum}')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=('prepare','run','method'))
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--g2',type=Path)
    parser.add_argument('--worker',type=Path,default=Path('runs/streaming/g2_sensitivity_20261113_v2'))
    parser.add_argument('--protocol',type=Path,default=Path('findings/streaming/g3_full_space_20261113/protocol.md'))
    parser.add_argument('--worker-python',default='/home/stark/Tools/anaconda3/envs/safeauto/bin/python')
    parser.add_argument('--controller-python',default='/tmp/overdrive-search-venv/bin/python')
    parser.add_argument('--name',choices=('overdrive','coordinate_forward','smac','random'))
    args=parser.parse_args();out=args.out.resolve()
    if args.action=='prepare':prepare(out,args.g2.resolve(),args.worker.resolve(),args.protocol.resolve(),args.worker_python,args.controller_python)
    elif args.action=='run':run(out)
    else:method(out,args.name)
