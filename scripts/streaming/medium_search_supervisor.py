"""Run the frozen E1 pilot/table serially with paid failures and budget gates."""
import argparse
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

from analyze_interaction_matrix import checks, measured
from toolbox_supervisor import save

NATIVE = '0_0_0_0_24_32'
HISTORICAL_P90 = {0: 28.1, 1: 154.1}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_controller(root):
    launch = root/'launch_freeze.json'
    if launch.exists():
        for name, expected in read(launch)['execution_clarification'].get('controller_sha256',{}).items():
            if digest(name)!=expected:raise ValueError('controller identity changed: '+name)


def verify(root):
    verify_controller(root)
    original = read(root/'freeze.json')
    launch_path = root/'launch_freeze.json'
    frozen = read(launch_path) if launch_path.exists() else original
    if launch_path.exists():
        amendment = frozen['execution_clarification']
        allowed_protocol = root.parents[2]/'findings/streaming/search_space_e0_20261112/protocol.md'
        if amendment['protocol_path']!=str(allowed_protocol) or not allowed_protocol.read_text().startswith(Path(amendment['original_protocol_path']).read_text()):
            raise ValueError('only an append to the registered protocol is authorized')
        if digest(root/'freeze.json')!=amendment['original_freeze_sha256'] or digest(amendment['original_protocol_path'])!=original['source_sha256'][amendment['protocol_path']] or digest(amendment['diff_path'])!=amendment['diff_sha256']:
            raise ValueError('invalid protocol clarification identity')
        expected = dict(original['source_sha256'])
        expected[amendment['protocol_path']] = digest(amendment['protocol_path'])
        if frozen['source_sha256']!=expected or any(frozen[k]!=v for k,v in original.items() if k!='source_sha256'):
            raise ValueError('clarification may only replace the authorized protocol hash')
    files = dict(frozen['source_sha256'], **frozen['input_source_sha256'])
    files.update({str(root/'programs'/k):v for k,v in frozen['program_sha256'].items()})
    manifest = read(root/'source/source_manifest.json')
    files.update({str(root/'source'/k):v for k,v in manifest['files'].items()})
    for name, expected in files.items():
        if digest(name) != expected: raise ValueError('frozen identity mismatch: '+name)
    for name in ('analyze_interaction_matrix.py','analyze_safeauto_quant.py','analyze_decode_tools.py'):
        if digest(Path(__file__).parent/name)!=digest(root/'source/scripts/streaming'/name):
            raise ValueError('live gate differs from frozen gate: '+name)
    task = read(root/'task.json')
    weights = {}
    for host, guest, _ in task['evaluation']['mounts']:
        if guest.endswith('/ckpts'):
            base = Path(host)
            paths = [base/'minddrive_rltrain.pth'] if (base/'minddrive_rltrain.pth').exists() else []
            paths += sorted((base/'llava-qwen2-0.5b').glob('*'))
            for path in paths:
                if path.is_file():
                    weights[str(path)] = dict(sha256=digest(path), size=path.stat().st_size,
                                             mtime_ns=path.stat().st_mtime_ns)
    if not any(k.endswith('minddrive_rltrain.pth') for k in weights):
        raise ValueError('missing checkpoint identity')
    return dict(verified_files=len(files), weights=weights, freeze_sha256=digest(root/'freeze.json'), launch_freeze_sha256=digest(launch_path) if launch_path.exists() else None,
                completed_epoch=time.time(), gpu_launches=0)


def forecast(progress, remaining):
    costs = dict(HISTORICAL_P90)
    for row in progress:
        costs[row['compile']] = max(costs[row['compile']], row['wall_s'])
    spent = sum(r['wall_s'] for r in progress)
    predicted = spent + sum(costs[int(json.loads(j['command'][j['command'].index('--options')+1])['compile'])] for j in remaining)
    return dict(spent_s=spent, stratum_cost_s=costs, remaining_jobs=len(remaining),
                confirmation_reserve_s=12*max(costs.values()),
                total_forecast_s=predicted+12*max(costs.values()))


def self_check(rows):
    if not rows or {r['repeat'] for r in rows}!={0,1}:
        raise ValueError('expected two measured repeats')
    a = [dict(r, repeat=0) for r in rows if r['repeat']==0]
    b = [dict(r, repeat=0) for r in rows if r['repeat']==1]
    return checks('minddrive', b, a)


def validate_rows(root, rows):
    task = read(root/'task.json')
    request_path = next(host for host, guest, _ in task['evaluation']['mounts'] if guest=='/requests.json')
    expected = {(repeat, str(frame['id'])) for repeat in (0,1) for frame in read(request_path)['frames']}
    observed = [(r['repeat'], str(r['sample_id'])) for r in rows]
    if len(observed)!=len(expected) or set(observed)!=expected:
        raise ValueError('incomplete or duplicated request ledger')
    if not rows or any(not math.isfinite(r['wall_ms']) or r['wall_ms']<=0 for r in rows):
        raise ValueError('invalid request timing')
    return statistics.mean(r['wall_ms'] for r in rows)


def summarize(root, entry, refs):
    path = root/entry['name']
    rows = measured('minddrive', path)
    loss = validate_rows(root, rows)
    result = dict(loss=loss, self_check=self_check(rows),
                  records=len(rows), record_sha256=digest(path/'evaluation/records.json'))
    phase_block = (entry['phase'], entry['block'])
    if entry['candidate']==NATIVE:
        if not result['self_check']['exact']:
            raise ValueError('native same-process replay failed')
        refs[phase_block] = rows
    if phase_block not in refs: raise ValueError('missing native reference')
    result.update(checks('minddrive', rows, refs[phase_block]))
    result['qualified'] = result['bounded']
    return result


def containers():
    return set(subprocess.check_output(['docker','ps','--filter','name=overdrive-agent-', '--format','{{.Names}}'],text=True).splitlines())


def confirmation_reserve(progress):
    return 12*max(list(HISTORICAL_P90.values())+[r['wall_s'] for r in progress])


def _run(root, out):
    identity = verify(root)
    save(out/'identity.json', identity)
    save(out/'supervisor_identity.json', dict(path=str(Path(__file__).resolve()), sha256=digest(__file__)))
    image = read(root/'task.json')['evaluation']['image']
    save(out/'container.json', json.loads(subprocess.check_output(['docker','image','inspect',image], text=True)))
    mapping = {r['name']:r for r in read(root/'mapping.json')}
    pilot, table = read(root/'pilot_jobs.json'), read(root/'table_jobs.json')
    progress, refs = [], {}
    stopped = None
    for index, job in enumerate(pilot+table):
        if index == len(pilot):
            prediction = forecast(progress, table)
            save(out/'pilot_budget_gate.json', prediction)
            if prediction['total_forecast_s']>43200:
                stopped = 'pilot forecast exceeds registered 12h'; break
        spent = sum(r['wall_s'] for r in progress)
        if spent + job['timeout_s'] + confirmation_reserve(progress) > 43200:
            stopped = 'remaining budget cannot preserve 12 confirmations'; break
        if shutil.disk_usage(root).free < 25*2**30:
            stopped = 'disk reserve below 25GiB'; break
        for name, attrs in identity['weights'].items():
            stat = Path(name).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(attrs['size'],attrs['mtime_ns']):
                stopped = 'weight identity changed'; break
        if stopped: break
        entry = mapping[job['name']]
        opts = json.loads(job['command'][job['command'].index('--options')+1])
        row = dict(entry, compile=opts['compile'], started_epoch=time.time())
        before_containers = containers()
        start = time.monotonic()
        print('START', job['name'], flush=True)
        active = dict(row, pid=None, before_containers=sorted(before_containers))
        save(out/'active.json', active)
        with (out/(job['name']+'.log')).open('w') as log:
            process = subprocess.Popen(job['command'], cwd=job['cwd'], env=dict(os.environ,**job['env']),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                save(out/'active.json', dict(active, pid=process.pid, heartbeat_epoch=time.time(),
                                             spent_s=spent, running_s=time.monotonic()-start))
                if time.monotonic()-start>job['timeout_s']:
                    os.killpg(process.pid, signal.SIGTERM)
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL); process.wait()
                    stopped = 'timeout; GPU cleanup must be checked'; break
                time.sleep(.1)
        leftovers = containers()-before_containers
        if leftovers:
            row['container_cleanup'] = {name:subprocess.run(['docker','rm','-f',name], capture_output=True, timeout=30).returncode for name in sorted(leftovers)}
            stopped = stopped or 'container remained after worker exit; cleaned up'
        row.update(returncode=process.returncode, wall_s=time.monotonic()-start)
        row['status'] = 'ok' if not row['returncode'] else 'failed'
        if row['returncode']:
            text = (out/(job['name']+'.log')).read_text()
            candidate_error = next((tag for tag in ('out of memory', 'torch._dynamo.exc.BackendCompilerFailed', 'torch._inductor.exc.InductorError') if tag.lower() in text.lower()), None)
            if candidate_error and entry['candidate']!=NATIVE:
                row.update(qualified=False, loss=None, failure=candidate_error)
            else: stopped = stopped or 'worker failed; infrastructure diagnosis required'
        else:
            try: row.update(summarize(root, entry, refs))
            except (ValueError,KeyError,FileNotFoundError) as error:
                stopped = 'collector/reference: '+str(error)
                row.update(status='invalid', error=str(error))
        progress.append(row)
        save(out/'progress.json', progress)
        (out/'active.json').unlink(missing_ok=True)
        print('END', job['name'], row['status'], round(row['wall_s'],3), 'qualified', row.get('qualified'), flush=True)
        if stopped: break
    (out/'active.json').unlink(missing_ok=True)
    result = dict(completed=len(progress), scheduled=len(pilot)+len(table),
                  spent_s=sum(r['wall_s'] for r in progress), stopped=stopped,
                  table_complete=len(progress)==len(pilot)+len(table) and not stopped)
    save(out/'finished.json', result)
    print(json.dumps(result), flush=True)
    return result


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    try:
        return _run(root, out)
    except BaseException as error:
        # Preserve paid work and stop explicitly even on host/container failures.
        out.mkdir(parents=True, exist_ok=True)
        progress = read(out/'progress.json') if (out/'progress.json').exists() else []
        active = read(out/'active.json') if (out/'active.json').exists() else None
        cleanup = []
        if active:
            if active.get('pid'):
                try: os.killpg(active['pid'],signal.SIGTERM)
                except ProcessLookupError: pass
            try:
                for name in containers()-set(active['before_containers']):
                    cleanup.append(dict(container=name,returncode=subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=30).returncode))
            except Exception as exc: cleanup.append(dict(error=str(exc)))
            if not any(r['name']==active['name'] for r in progress):
                progress.append(dict(name=active['name'],phase=active['phase'],block=active['block'],
                    candidate=active['candidate'],compile=active['compile'],status='invalid',
                    wall_s=max(0,time.time()-active['started_epoch']),error=str(error)))
                save(out/'progress.json',progress)
        result=dict(completed=len(progress),scheduled=264,spent_s=sum(r['wall_s'] for r in progress),
                    table_complete=False,stopped=type(error).__name__+': '+str(error),cleanup=cleanup)
        save(out/'finished.json',result)
        (out/'active.json').unlink(missing_ok=True)
        print(json.dumps(result),flush=True)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    if a.verify_only:
        result=verify(a.root.resolve());save(a.out,result);print(json.dumps(dict(verified_files=result['verified_files'],weight_files=len(result['weights']))))
    else:
        result=run(a.root.resolve(),a.out.resolve())
        if not result['table_complete']:raise SystemExit(1)
