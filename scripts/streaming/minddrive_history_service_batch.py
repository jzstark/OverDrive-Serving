"""Experiment B launcher: freeze sources, wait for Experiment A and an idle GPU, run four processes.

Jobs: (native, qualified) x (start 0, start 1), one attempt each, 30 min per job, 2 h campaign.
--smoke runs one short qualified process (12 inputs, two rules) into a separate development directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from toolbox_supervisor import run, save

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_A = ROOT / 'runs/streaming/batching_freshness_20261120/state.json'
TERMINAL = ('complete', 'failed', 'timeout', 'blocked')


def gpu_busy():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=30)
    return out.returncode != 0 or bool(out.stdout.strip())


def command(task, source, result, name, args):
    prior = ROOT / 'runs/streaming/interaction_20261103'
    upstream = prior / 'minddrive_closed_loop/upstream'
    mounts = [m for m in task['evaluation']['mounts'] if not m[1].startswith('/evaluator')]
    mounts = [(str(upstream) if b == '/opt/MindDrive' else a, b, c) for a, b, c in mounts]
    mounts += [(str(source), '/repo', False), (str(prior / 'minddrive_closed_loop/binding'), '/work', False),
               (str(prior / 'minddrive_artifact/build/evaluation/artifact'), '/artifact_seed', False),
               (str(ROOT / 'runs/streaming/minddrive_20hz_capture_v1/model_capture'), '/capture', False),
               (str(result), '/out', True)]
    env = task['evaluation']['env'].copy()
    env['PYTHONPATH'] = '/repo/scripts/streaming:/repo/research/feature_urgency/inference_overlap:/repo:' + env['PYTHONPATH']
    cmd = ['docker', 'run', '--rm', '--name', name, '--network', 'none', '--gpus', 'all', '--user', '1000:1000',
           '--read-only', '--tmpfs', '/tmp:rw,exec,size=4g', '--shm-size=1g']
    for a, b, writable in mounts:
        cmd += ['-v', a + ':' + b + (':rw' if writable else ':ro')]
    for k, v in env.items():
        cmd += ['-e', k + '=' + v]
    return cmd + ['-w', '/opt/MindDrive', task['evaluation']['image'], '/opt/conda/envs/md/bin/python',
                  '/repo/scripts/streaming/minddrive_history_service_worker.py'] + args


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    source = a.out / 'source'
    for name in ('scripts/streaming', 'adapters', 'harness', 'research/feature_urgency/inference_overlap'):
        for f in (ROOT / name).rglob('*.py'):
            q = source / f.relative_to(ROOT); q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, q)
    hashes = {str(f.relative_to(source)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source.rglob('*.py')}
    task = json.loads((ROOT / 'runs/streaming/interaction_20261103/minddrive_artifact/build_task.json').read_text())
    if a.smoke:
        specs = [('qualified', 0, ['--frames', '12', '--rules', 'ordinary', 'every2'])]
    else:
        specs = [('native', 0, []), ('qualified', 0, []), ('native', 1, []), ('qualified', 1, [])]
    jobs = []
    for build, start, extra in specs:
        name = f'{build}_start{start}'
        result = a.out / 'results' / name; result.mkdir(parents=True)
        container = f'overdrive-history-service-{name}-{int(time.time())}'.replace('_', '-')
        jobs.append(dict(name=name, cwd=str(ROOT), env={}, timeout_s=1800, container=container,
                         command=command(task, source, result, container,
                                         ['--build', build, '--start', str(start)] + extra)))
    protocol = ROOT / 'findings/streaming/minddrive_history_service_20261121/protocol.md'
    save(a.out / 'frozen.json', dict(jobs=jobs, sources=hashes, smoke=a.smoke,
         protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
         head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), epoch=time.time()))
    while True:
        state = json.loads(EXPERIMENT_A.read_text()) if EXPERIMENT_A.exists() else {}
        reason = None
        if state.get('status') not in TERMINAL:
            reason = 'waiting for Experiment A'
        elif shutil.disk_usage(ROOT).free < 25 * 2**30:
            reason = 'disk reserve'
        elif gpu_busy():
            reason = 'GPU busy'
        else:
            time.sleep(30)
            if gpu_busy():
                reason = 'GPU busy on second check'
        if reason is None:
            break
        save(a.out / 'waiting.json', dict(reason=reason, epoch=time.time())); time.sleep(60)
    for name, digest in hashes.items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    run(jobs, a.out / 'supervisor', 900 if a.smoke else 7200)


if __name__ == '__main__':
    main()
