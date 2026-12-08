"""Closed-loop MindDrive driven by plans of a fixed age (protocol: stale_plan_closed_loop_20261121).

Native build, official Bench2Drive evaluator, traffic seed 0, synchronous 20 Hz. Each run starts a
fresh CARLA server. One attempt per run, no retries; a failed run is recorded and the queue moves on.
--smoke runs route 24211 at 500 ms into a separate development directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from safeauto_certificate_batch import sha
from search_space_batch import ROOT, snapshot
from toolbox_supervisor import save

PRIOR = ROOT/'runs/streaming/interaction_20261103/minddrive_closed_loop'
FINDINGS = ROOT/'findings/streaming/stale_plan_closed_loop_20261121'
CARLA = '/home/stark/software/carla0915/CarlaUE4.sh'
ROUTES = [('24211', 'DynamicObjectCrossing'), ('24224', 'DynamicObjectCrossing'),
          ('24206', 'ParkingCrossingPedestrian'), ('27515', 'PedestrianCrossing'),
          ('24330', 'HardBreakRoute'), ('25358', 'StaticCutIn')]
AGES_MS = [0, 200, 500, 1000]
RUN_LIMIT_S = 2400
CAMPAIGN_LIMIT_S = 5 * 3600


def read(p):
    return json.loads(Path(p).read_text())


def gpu_busy():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=30)
    return out.returncode != 0 or bool(out.stdout.strip())


def plan(smoke):
    if smoke:
        return [('24211', 'DynamicObjectCrossing', 500)]
    # Rotate the age order per route so no age always runs first or last.
    return [(r, s, AGES_MS[(i + k) % 4]) for i, (r, s) in enumerate(ROUTES) for k in range(4)]


def command(out, runout, name, route, scenario, age):
    task = read(PRIOR/'task.json')
    env = dict(task['evaluation']['env'])
    env.update(OD_PRECISION='native', OD_CURRENT_CANDIDATE='0', OD_ROUTE=route, OD_SCENARIO=scenario,
               OD_PLAN_AGE_MS=str(age), SAVE_PATH='/tmp/overdrive_visualize', CARLA_ROOT='/host/carla',
               IS_BENCH2DRIVE='1', SCENARIO_RUNNER_ROOT='/opt/Bench2Drive/scenario_runner',
               PYTHONPATH='/work:/opt/OverDrive_src/scripts/streaming:/opt/OverDrive_src:/opt/MindDrive:'
                          '/opt/Bench2Drive/leaderboard:/opt/Bench2Drive/scenario_runner:/opt/carla_pythonapi')
    frozen = read(PRIOR/'frozen.json')
    mounts = [(out/'source', '/opt/OverDrive_src'), (PRIOR/'upstream', '/opt/MindDrive'),
              (PRIOR/'binding', '/work'), (Path(frozen['seed']), '/artifact_seed'),
              (PRIOR/'delivery_identity.json', '/delivery_identity.json')]
    for src, target, _ in task['evaluation']['mounts']:
        if target in ('/opt/MindDrive/ckpts', '/opt/MindDrive/Bench2DriveZoo/ckpts', '/opt/MindDrive/Bench2DriveZoo/team_code',
                      '/opt/Bench2Drive', '/inputs', '/requests.json') or target.endswith('.so'):
            mounts.append((Path(src), target))
    md = Path('/home/stark/Code/overdrive_upstream/MindDrive')
    b2d = Path('/home/stark/Code/overdrive_upstream/Bench2Drive')
    mounts += [(md/'data', '/opt/MindDrive/data'), (b2d/'leaderboard', '/opt/MindDrive/leaderboard')]
    cmd = ['docker', 'run', '--rm', '--name', name, '--gpus', 'all', '--net=host', '-w', '/opt/MindDrive']
    for k, v in env.items():
        cmd += ['-e', k+'='+v]
    for src, target in mounts:
        cmd += ['-v', str(src)+':'+target+':ro']
    return cmd + ['-v', str(runout)+':/out', task['evaluation']['image'],
                  '/opt/conda/envs/md/bin/python', '-m', 'adapters.minddrive.measurement.stale_plan_launcher']


def summarize(runout, route, scenario, age):
    row = dict(name=runout.name, route=route, scenario=scenario, age_ms=age,
               status=(runout/'status.txt').read_text().strip() if (runout/'status.txt').exists() else None,
               execution=read(runout/'execution.json') if (runout/'execution.json').exists() else None)
    try:
        audit = read(runout/'scenario_audit.json')
        result = read(runout/'simulation_results.json')
        records = result['_checkpoint']['records']
        assert len(records) == 1 and audit['created'] == [scenario] and audit['pending'] == 0
        rec = records[0]
        events = rec['infractions']
        identity = read(runout/'model_identity.json')
        assert identity['mode'] == 'native' and identity['plan_age_ms'] == age
        held = [json.loads(line) for line in (runout/'held_plans.jsonl').read_text().splitlines()]
        row.update(complete=True, entry_status=result['entry_status'], route_status=rec['status'],
                   scores=rec['scores'], infractions={k: len(v) for k, v in events.items()},
                   collisions=sum(len(v) for k, v in events.items() if k.startswith('collisions_')),
                   ticks=len(held), held_from_older_source=sum(h['source_step'] is not None and h['source_step'] < h['step'] for h in held),
                   stop_ticks=sum(h['source_step'] is None for h in held),
                   files_sha256={f.name: sha(f) for f in runout.glob('*.json')})
    except Exception as exc:  # recorded, not hidden; the run counts as failed
        row.update(complete=False, error=repr(exc))
    return row


def execute(out, route, scenario, age, deadline):
    name = f'{route}_{age:04d}ms'
    runout = out/'runs'/name
    runout.mkdir(parents=True)
    container = 'od-stale-'+name+'-'+str(os.getpid())
    server = None
    rc = None
    start = time.time()
    try:
        with (runout/'carla.log').open('w') as serverlog:
            server = subprocess.Popen([CARLA, '-RenderOffScreen', '-carla-rpc-port=2000', '-nosound'],
                                      stdout=serverlog, stderr=subprocess.STDOUT, start_new_session=True)
            image = read(PRIOR/'frozen.json')['image']
            ready = False
            with (runout/'preflight.log').open('w') as log:
                for _ in range(30):
                    if server.poll() is not None:
                        raise RuntimeError('CARLA exited before ready')
                    check = subprocess.run(['docker', 'run', '--rm', '--net=host', image, '/opt/conda/envs/md/bin/python', '-c',
                        'import carla;c=carla.Client("localhost",2000);c.set_timeout(3);'
                        'assert c.get_server_version()==c.get_client_version()=="0.9.15"'],
                        stdout=log, stderr=subprocess.STDOUT, timeout=15)
                    if check.returncode == 0:
                        ready = True
                        break
                    time.sleep(2)
            if not ready:
                raise RuntimeError('CARLA readiness timeout')
            cmd = command(out, runout, container, route, scenario, age)
            save(runout/'command.json', cmd)
            with (runout/'run.log').open('w') as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=max(1, min(start+RUN_LIMIT_S, deadline)-time.time())).returncode
    except Exception as exc:
        (runout/'launcher_error.txt').write_text(repr(exc)+'\n')
    finally:
        subprocess.run(['docker', 'stop', '-t', '5', container], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=30)
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=10)
        (runout/'status.txt').write_text('RUN_EXIT=%s\n' % rc)
        save(runout/'execution.json', dict(returncode=rc, wall_s=time.time()-start))
    return summarize(runout, route, scenario, age)


def report(out, rows, error, smoke):
    result = dict(status='complete' if not error and all(r.get('complete') for r in rows) else 'incomplete',
                  error=error, rows=rows, run=str(out),
                  scope='native MindDrive, official Bench2Drive evaluator, traffic seed 0, synchronous 20 Hz; '
                        'model runs every tick, the controller follows a plan of the stated age moved to the current '
                        'frame and resampled at its age')
    save(out/'result.json', result)
    if smoke:
        return result
    FINDINGS.mkdir(parents=True, exist_ok=True)
    slim = [{k: v for k, v in r.items() if k != 'files_sha256'} for r in rows]
    save(FINDINGS/'results.json', dict(result, rows=slim))
    lines = ['# Stale plans in closed loop: results', '', result['scope'], '',
             '| Route | Scenario | Age ms | Driving score | Route completion % | Collisions | Status |',
             '|---|---|---:|---:|---:|---:|---|']
    for r in rows:
        s = r.get('scores', {})
        lines.append('| %s | %s | %d | %s | %s | %s | %s |' % (
            r['route'], r['scenario'], r['age_ms'],
            '%.2f' % s['score_composed'] if s else '—', '%.2f' % s['score_route'] if s else '—',
            r.get('collisions', '—'), r.get('route_status', r.get('error', 'failed'))))
    lines += ['', 'Status: %s; error: %s. Raw runs: `%s`.' % (result['status'], error, out)]
    (FINDINGS/'results.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = snapshot(out/'source')
    jobs = plan(a.smoke)
    protocol = FINDINGS/'protocol.md'
    save(out/'frozen.json', dict(jobs=jobs, smoke=a.smoke, run_limit_s=RUN_LIMIT_S, campaign_limit_s=CAMPAIGN_LIMIT_S,
         source_manifest_sha256=sha(source/'source_manifest.json'),
         protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
         head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), epoch=time.time()))
    while True:
        reason = 'disk reserve' if shutil.disk_usage(ROOT).free < 25*2**30 else ('GPU busy' if gpu_busy() else None)
        if reason is None:
            time.sleep(30)
            reason = 'GPU busy on second check' if gpu_busy() else None
        if reason is None:
            break
        save(out/'waiting.json', dict(reason=reason, epoch=time.time()))
        time.sleep(60)
    deadline = time.time() + (3600 if a.smoke else CAMPAIGN_LIMIT_S)
    rows, error = [], None
    try:
        check = out/'import_check'
        check.mkdir()
        cmd = command(out, check, 'od-stale-import-'+str(os.getpid()), '24211', 'DynamicObjectCrossing', 0)
        i = cmd.index('--gpus')
        del cmd[i:i+2]
        cmd[cmd.index('--net=host')] = '--network=none'
        cmd = cmd[:-2] + ['-c', 'import adapters.minddrive.measurement.stale_plan_agent; '
                                'import adapters.minddrive.measurement.stale_plan_launcher; print("STALE_IMPORT_OK")']
        with (check/'log.txt').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=120, check=True)
        for route, scenario, age in jobs:
            if time.time() + 300 > deadline:
                error = 'campaign wall limit before %s/%d' % (route, age)
                break
            save(out/'active.json', dict(route=route, age_ms=age, epoch=time.time(), deadline=deadline))
            rows.append(execute(out, route, scenario, age, deadline))
            save(out/'rows.json', rows)
    except Exception as exc:
        error = repr(exc)
    result = report(out, rows, error, a.smoke)
    print(json.dumps(dict(status=result['status'], runs=len(rows), error=error)), flush=True)


if __name__ == '__main__':
    def stop(signum, frame):
        raise RuntimeError('received signal '+str(signum))
    signal.signal(signal.SIGTERM, stop)
    main()
