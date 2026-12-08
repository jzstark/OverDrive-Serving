"""Serial, bounded development jobs. No retries, shell evaluation or new search."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def validate(jobs):
    names = [j['name'] for j in jobs]
    if len(names) != len(set(names)):
        raise ValueError('duplicate job')
    known = set()
    for j in jobs:
        if not j['name'].replace('_', '').isalnum() or not 0 < j['timeout_s'] <= 14400:
            raise ValueError('invalid name or timeout')
        if not j['command'] or any(not isinstance(x, str) for x in j['command']):
            raise ValueError('argument vector required')
        if not set(j.get('needs', [])).issubset(known):
            raise ValueError('dependencies must precede job')
        known.add(j['name'])


def run(jobs, out, max_wall_s=None):
    validate(jobs)
    if max_wall_s is not None and max_wall_s <= 0:
        raise ValueError('positive campaign wall limit required')
    deadline = time.monotonic()+max_wall_s if max_wall_s is not None else None
    out.mkdir(exist_ok=False, parents=True)
    save(out/'jobs.json', jobs)
    rows = []
    for job in jobs:
        if deadline is not None and time.monotonic() >= deadline:
            save(out/'stopped.json', dict(reason='campaign_wall_limit', next_job=job['name']))
            break
        completed = {r['name'] for r in rows if r['status'] == 'ok'}
        row = dict(name=job['name'], started_epoch=time.time())
        if not set(job.get('needs', [])).issubset(completed):
            row['status'] = 'dependency_failed'
        elif shutil.disk_usage(out).free < 25*2**30:
            row['status'] = 'disk_reserve'
        else:
            env = dict(os.environ, **job.get('env', {}))
            with (out/(job['name']+'.log')).open('w') as log:
                process = subprocess.Popen(job['command'], cwd=job['cwd'], env=env,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while process.poll() is None:
                    save(out/'active.json', dict(name=job['name'], pid=process.pid,
                        started_epoch=row['started_epoch'], heartbeat_epoch=time.time()))
                    if (time.time()-row['started_epoch'] > job['timeout_s'] or
                            (deadline is not None and time.monotonic() >= deadline)):
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        # Docker daemon is outside the subprocess group.
                        if job.get('container'):
                            cleanup = subprocess.run(['docker', 'rm', '-f', job['container']],
                                stdout=log, stderr=log, timeout=30)
                            row['container_cleanup_returncode'] = cleanup.returncode
                        row['status'] = 'timeout'
                        break
                    time.sleep(2)
                row['returncode'] = process.returncode
                row.setdefault('status', 'ok' if process.returncode == 0 else 'failed')
        row['wall_s'] = time.time()-row['started_epoch']
        rows.append(row)
        save(out/'progress.json', rows)
        print(json.dumps(row), flush=True)
        if row['status'] == 'timeout':
            # No further GPU work after uncertain timeout cleanup.
            break
    save(out/'finished.json', dict(records=rows, scheduled=len(jobs),
        all_ok=len(rows)==len(jobs) and all(r['status']=='ok' for r in rows)))
    (out/'active.json').unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-wall-s', type=float)
    args = parser.parse_args()
    run(json.loads(args.jobs.read_text()), args.out, args.max_wall_s)
