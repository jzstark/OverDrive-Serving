"""Recoverable serial queue for frozen, checkpoint-aware experiment runners.

Queue tasks own scientific checkpoints and cumulative costs. A small surviving
wrapper owns each process exit receipt, so a supervisor restart can adopt work.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_identity(pid):
    stat=Path(f'/proc/{pid}/stat').read_text();tail=stat[stat.rfind(')')+2:].split()
    return dict(pid=pid,pgid=os.getpgid(pid),proc_start_ticks=int(tail[19]),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),process_state=tail[0])


def alive(identity):
    try:current=process_identity(identity['pid'])
    except (FileNotFoundError,ProcessLookupError):return False
    return current['process_state']!='Z' and all(current[k]==identity[k] for k in ('pid','pgid','proc_start_ticks','boot_id'))


def signal_owned(identity,sig):
    if alive(identity):
        # The caller must register session leaders, never arbitrary descendants.
        if identity['pgid']!=identity['pid']:raise ValueError('owned cleanup requires session leader')
        try:os.killpg(identity['pgid'],sig)
        except ProcessLookupError:pass


def task_state(task):
    path=Path(task.get('state_path',str(Path(task['root'])/'state.json')))
    return read(path) if path.exists() else {}


def owned_workers(task):
    """Recover launch identities before the runner's next heartbeat checkpoint.

    active.json lacks a boot identity; it is never sufficient authorization to
    signal a process. Only the full worker receipt or checkpoint is accepted.
    """
    candidates=list(task_state(task).get('workers',[]))
    oracle=Path(task['root'])/'oracle'
    if oracle.is_dir() and not oracle.is_symlink():
        count=0
        for directory,subdirs,files in os.walk(oracle,followlinks=False):
            relative=Path(directory).relative_to(oracle)
            if len(relative.parts)>=3:subdirs[:]=[]
            for name in files:
                if not (name.startswith('q') and name.endswith('.worker.json')):continue
                path=Path(directory)/name
                if path.is_symlink():continue
                count+=1
                if count>10000:raise ValueError('oracle worker receipt scan exceeds task bound')
                row=read(path)
                candidates.append(dict(pid=row.get('worker_pid'),pgid=row.get('worker_pgid'),
                    proc_start_ticks=row.get('worker_proc_start_ticks'),boot_id=row.get('worker_boot_id')))
    workers={}
    for row in candidates:
        if (not all(isinstance(row.get(key),int) and not isinstance(row[key],bool) and row[key]>0
                    for key in ('pid','pgid','proc_start_ticks'))
                or row['pid']!=row['pgid'] or not isinstance(row.get('boot_id'),str) or not row['boot_id']):
            continue
        key=tuple(row[k] for k in ('pid','pgid','proc_start_ticks','boot_id'))
        workers[key]=row
    return list(workers.values())


def clean_workers(task):
    workers=owned_workers(task)
    for worker in workers:signal_owned(worker,signal.SIGTERM)
    if workers:time.sleep(.2)
    for worker in workers:signal_owned(worker,signal.SIGKILL)
    until=time.monotonic()+2.
    while any(alive(w) for w in workers) and time.monotonic()<until:time.sleep(.05)
    if any(alive(w) for w in workers):raise RuntimeError('owned worker has not exited')


def validate(queue):
    seen=set()
    for task in queue['tasks']:
        name=task['id']
        if not name.replace('_','').replace('-','').isalnum() or name in seen:raise ValueError('invalid/duplicate task ID')
        if not task['argv'] or not all(isinstance(a,str) for a in task['argv']):raise ValueError('argv required')
        for field in ('cwd','root','terminal'):
            if not Path(task[field]).is_absolute():raise ValueError(field+' must be absolute')
        if 'state_path' in task and not Path(task['state_path']).is_absolute():
            raise ValueError('state_path must be absolute')
        if not set(task.get('requires',[]))<=seen:raise ValueError('dependencies must precede task')
        if task.get('max_attempts',3)<1 or task['timeout_s']<=0:raise ValueError('invalid task budget')
        seen.add(name)
    if not Path(queue['gpu_lock']).is_absolute():raise ValueError('absolute GPU lock required')
    if queue.get('wait_timeout_s',72*3600)<=0:raise ValueError('positive resource waiting cap required')


def freeze(queue_path,out):
    queue=read(queue_path);validate(queue)
    out.mkdir(parents=True,exist_ok=False)
    save(out/'queue.json',queue)
    shutil.copy2(Path(__file__).resolve(),out/'h_followup_supervisor.py')
    files=[out/'queue.json',out/'h_followup_supervisor.py']
    for task in queue['tasks']:
        for path,expected in task.get('source_sha256',{}).items():
            if digest(path)!=expected:raise ValueError('task source changed: '+path)
    save(out/'frozen.json',dict(source_sha256={str(p):digest(p) for p in files},
        prepared_epoch=time.time(),queue_source=str(queue_path)))


def verify(out):
    frozen=read(out/'frozen.json');auth=read(out/'authorization.json')
    if auth.get('approved') is not True or auth.get('freeze_sha256')!=digest(out/'frozen.json'):
        raise ValueError('matching queue authorization required')
    for path,expected in frozen['source_sha256'].items():
        if digest(path)!=expected:raise ValueError('queue identity changed: '+path)
    queue=read(out/'queue.json');validate(queue)
    for task in queue['tasks']:
        for path,expected in task.get('source_sha256',{}).items():
            if digest(path)!=expected:raise ValueError('task identity changed: '+path)
    return queue


def worker(attempt,lock_fd):
    """Survives supervisor death; captures exact runner lifetime and exit."""
    request=read(attempt/'launch.json');task=request['task'];start=time.monotonic();epoch=time.time()
    identity=process_identity(os.getpid());process=None;code=None;reason=None
    receipt=dict(wrapper=identity,started_epoch=epoch,started_monotonic=start,heartbeat_epoch=epoch)
    save(attempt/'worker.json',receipt)
    # This FD shares the parent's open file description: closing parent does not release the GPU lease.
    owner=dict(queue=request['queue'],task=task['id'],attempt=str(attempt),wrapper=identity,acquired_epoch=epoch,lease_status='held')
    os.ftruncate(lock_fd,0);os.lseek(lock_fd,0,os.SEEK_SET);os.write(lock_fd,json.dumps(owner).encode());os.fsync(lock_fd)
    try:
        env=dict(os.environ,**request.get('environment',{}),H_SUPERVISOR_ATTEMPT_DIR=str(attempt),
            H_SUPERVISOR_TASK_ATTEMPTS=str(attempt.parent))
        with (attempt/'runner.log').open('ab') as log:
            process=subprocess.Popen(task['argv'],cwd=task['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT)
            receipt['runner']=process_identity(process.pid);save(attempt/'worker.json',receipt)
            while process.poll() is None:
                receipt.update(heartbeat_epoch=time.time(),running_wall_s=time.monotonic()-start)
                save(attempt/'worker.json',receipt)
                checkpoint=task_state(task)
                heartbeat=checkpoint.get('heartbeat_epoch',epoch)
                fresh=bool(checkpoint) and heartbeat>=epoch
                heartbeat_limit=task.get('heartbeat_timeout_s',180.) if fresh else task.get('startup_timeout_s',600.)
                if not fresh:heartbeat=epoch
                if time.monotonic()-start>=request['remaining_s']:raise TimeoutError('task cumulative execution deadline')
                if time.time()-heartbeat>heartbeat_limit:raise TimeoutError('runner heartbeat stalled')
                time.sleep(request.get('poll_s',1.))
            code=process.returncode
    except BaseException as error:
        reason=f'{type(error).__name__}: {error}'
        clean_workers(task)
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            code=process.returncode
    finally:
        save(attempt/'exit.json',dict(started_epoch=epoch,finished_epoch=time.time(),
            started_monotonic=start,finished_monotonic=time.monotonic(),wall_s=time.monotonic()-start,
            returncode=code,reason=reason,wrapper=identity))
        owner.update(lease_status='released',lease_released_epoch=time.time(),returncode=code)
        os.ftruncate(lock_fd,0);os.lseek(lock_fd,0,os.SEEK_SET);os.write(lock_fd,json.dumps(owner).encode());os.fsync(lock_fd)
        os.close(lock_fd)


def reconcile_account(task,record):
    terminal=Path(task['terminal']);checkpoint=task_state(task)
    final=read(terminal) if terminal.exists() else {}
    if final.get('status') in ('complete','blocked'):
        value=final
        if value.get('cost_s',value.get('total_cost_s',-1))+1e-6<checkpoint.get('cost_s',0.):
            raise ValueError('terminal cost below persisted checkpoint')
    else:
        value=max((final,checkpoint),key=lambda r:r.get('cost_s',r.get('total_cost_s',0.)))
    if not value:return record
    cost=value.get('cost_s',value.get('total_cost_s'))
    if cost is None or not math.isfinite(cost) or cost<0:raise ValueError('missing/invalid cumulative runner cost')
    ids=value.get('completed_ids')
    if not isinstance(ids,list) or len(ids)!=len(set(ids)):raise ValueError('unique completed_ids required')
    if cost+1e-6<record.get('cost_s',0.) or not set(record.get('completed_ids',[]))<=set(ids):
        raise ValueError('runner checkpoint lost paid cost/completed work')
    return dict(record,cost_s=cost,completed_ids=ids,query_count=value.get('query_count'),runner_status=value.get('status'))


def resource_status(queue,task,environment):
    needed=task.get('reserve_bytes',25*2**30)+task.get('estimated_growth_bytes',2*2**30)
    free=shutil.disk_usage(task['cwd']).free
    if free<needed:return dict(ready=False,reason='disk',free_bytes=free,required_bytes=needed)
    command=queue.get('gpu_probe_argv')
    if command:
        try:probe=subprocess.run(command,capture_output=True,text=True,timeout=15,env=environment)
        except (subprocess.SubprocessError,OSError) as error:return dict(ready=False,reason='gpu_probe',detail=repr(error))
        if probe.returncode or probe.stdout.strip():
            return dict(ready=False,reason='gpu_busy_or_probe_failed',returncode=probe.returncode,
                stdout=probe.stdout.strip(),stderr=probe.stderr.strip())
    return dict(ready=True,free_bytes=free,required_bytes=needed)


def total_cost(queue, records):
    groups={}
    for task in queue['tasks']:
        group=task.get('cost_group',task['id'])
        groups[group]=max(groups.get(group,0.),records.get(task['id'],{}).get('cost_s',0.))
    return sum(groups.values())


def try_lease(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600)
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:os.close(fd);return None
    return fd


def terminal_status(task):
    path=Path(task['terminal'])
    return read(path).get('status') if path.exists() else None


def execute_queue(out):
    queue=verify(out);supervisor_fd=try_lease(out/'supervisor.lock')
    if supervisor_fd is None:raise RuntimeError('another supervisor owns this queue')
    state_path=out/'state.json'
    state=read(state_path) if state_path.exists() else dict(tasks={},started_epoch=time.time())
    poll=queue.get('poll_s',1.);environment=dict(os.environ,**queue.get('environment',{}))
    active=None;children={}
    def persist(stage,**details):
        state.update(status=stage,heartbeat_epoch=time.time(),**details);save(state_path,state)
        save(out/'active.json',dict(stage=stage,heartbeat_epoch=time.time(),**details))
    try:
        for task in queue['tasks']:
            name=task['id'];record=state['tasks'].setdefault(name,dict(status='pending',cost_s=0.,completed_ids=[]))
            if any(state['tasks'][dep]['status']!='complete' for dep in task.get('requires',[])):
                record.update(status='blocked',reason='dependency incomplete');persist('running',task=name);continue
            attempts=out/'tasks'/name/'attempts';attempts.mkdir(parents=True,exist_ok=True)
            while True:
                record.update(reconcile_account(task,record));persist('checking',task=name)
                history=sorted(attempts.glob('[0-9][0-9][0-9][0-9]'))
                current=history[-1] if history else None
                live=None
                if current and (current/'worker.json').exists():
                    info=read(current/'worker.json')
                    if alive(info['wrapper']):live=info['wrapper']
                    elif not (current/'exit.json').exists():
                        clean_workers(task)
                        runner=info.get('runner')
                        if runner and alive(runner):
                            current_runner=process_identity(runner['pid'])
                            if current_runner['pgid']!=info['wrapper']['pgid']:raise ValueError('runner changed process group')
                            for sig in (signal.SIGTERM,signal.SIGKILL):
                                if alive(runner):
                                    try:os.killpg(current_runner['pgid'],sig)
                                    except ProcessLookupError:pass
                                    time.sleep(.2)
                        uncertainty=dict(reason='wrapper lost before exit receipt',wall_s=None,
                            wall_lower_s=info.get('running_wall_s',0.),last_heartbeat_epoch=info['heartbeat_epoch'])
                        save(current/'lost_wrapper.json',uncertainty)
                        record.update(status='blocked',reason=uncertainty['reason'],uncertain_attempt=uncertainty)
                        break
                if live:
                    active=(task,current,live)
                    receipt=read(current/'worker.json')
                    spent=sum(read(p/'exit.json')['wall_s'] for p in history if (p/'exit.json').exists())
                    elapsed=time.monotonic()-receipt['started_monotonic']
                    if spent+elapsed>task['timeout_s']:
                        clean_workers(task);signal_owned(live,signal.SIGTERM)
                        record.update(status='blocked',reason='task cumulative timeout')
                    persist('running',task=name,attempt=str(current),wrapper_pid=live['pid'])
                    time.sleep(poll);continue
                active=None
                if current and (current/'launched.json').exists():
                    pid=read(current/'launched.json')['wrapper']['pid']
                    if pid in children:children.pop(pid).wait(timeout=2)
                if current and not (current/'worker.json').exists() and not (current/'exit.json').exists():
                    age=time.time()-read(current/'launch.json')['created_epoch']
                    if age<10:time.sleep(poll);continue
                    record.update(status='blocked',reason='launch has no worker identity after startup grace',
                        uncertain_attempt=dict(path=str(current),wall_s=None))
                    break
                if current and (current/'exit.json').exists():
                    clean_workers(task)
                    if not (current/'terminal.json').exists():
                        save(current/'terminal.json',dict(status=terminal_status(task),
                            exit=read(current/'exit.json'),task_cost_s=record['cost_s'],completed_ids=record['completed_ids']))
                status=terminal_status(task)
                if status=='complete':record.update(status='complete',terminal=task['terminal']);break
                if status=='blocked' or record.get('reason')=='task cumulative timeout':
                    record.update(status='blocked',reason=record.get('reason','runner blocked'));break
                failures=sum(1 for p in history if (p/'terminal.json').exists() and
                    read(p/'terminal.json')['status']!='waiting_resources' and read(p/'exit.json').get('returncode')!=75)
                if failures>=task.get('max_attempts',3):record.update(status='blocked',reason='restart limit');break
                if time.time()-state['started_epoch']>queue.get('wait_timeout_s',72*3600):
                    record.update(status='blocked',reason='queue wait limit');break
                lease=try_lease(queue['gpu_lock'])
                resource=resource_status(queue,task,environment) if lease is not None else dict(ready=False,reason='gpu_lease_busy')
                if not resource['ready']:
                    if lease is not None:os.close(lease)
                    persist('waiting_resources',task=name,resource=resource);time.sleep(poll);continue
                spent=sum(read(p/'exit.json')['wall_s'] for p in history if (p/'exit.json').exists())
                if spent>=task['timeout_s']:
                    os.close(lease);record.update(status='blocked',reason='task cumulative timeout');break
                attempt=attempts/f'{len(history)+1:04d}';attempt.mkdir()
                save(attempt/'launch.json',dict(task=task,queue=str(out),created_epoch=time.time(),
                    created_monotonic=time.monotonic(),remaining_s=task['timeout_s']-spent,
                    environment=queue.get('environment',{}),poll_s=min(poll,1.)))
                command=[sys.executable,str(out/'h_followup_supervisor.py'),'worker','--out',str(attempt),'--lock-fd',str(lease)]
                try:
                    with (attempt/'wrapper.log').open('ab') as wrapper_log:
                        process=subprocess.Popen(command,start_new_session=True,pass_fds=(lease,),
                            stdout=wrapper_log,stderr=subprocess.STDOUT)
                    children[process.pid]=process
                    save(attempt/'launched.json',dict(wrapper=process_identity(process.pid),epoch=time.time()))
                except Exception as error:
                    save(attempt/'exit.json',dict(returncode=None,wall_s=0.,reason=repr(error),finished_epoch=time.time()))
                finally:os.close(lease)
                persist('launched',task=name,attempt=str(attempt));time.sleep(poll)
            exits=[read(p) for p in attempts.glob('*/exit.json')]
            record['attempt_wall_s']=sum(r['wall_s'] for r in exits if r.get('wall_s') is not None)
            record['attempt_receipts']=len(exits)
            persist('task_finished',task=name)
        status='complete' if all(r['status']=='complete' for r in state['tasks'].values()) else 'blocked'
        save(out/'finished.json',dict(status=status,tasks=state['tasks'],
            cost_s=total_cost(queue,state['tasks']),finished_epoch=time.time()))
        persist(status)
    except BaseException as error:
        # Parent failure leaves wrapper/runner alive and leased. Restart adopts it.
        save(out/'supervisor_error.json',dict(error=f'{type(error).__name__}: {error}',epoch=time.time(),
            live_attempt=str(active[1]) if active else None))
        raise
    finally:
        for process in children.values():
            if process.poll() is not None:process.wait()
        os.close(supervisor_fd)
        if (out/'finished.json').exists():(out/'active.json').unlink(missing_ok=True)


def interrupted(signum,frame):raise RuntimeError('interrupted by signal '+str(signum))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker'))
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--queue',type=Path)
    parser.add_argument('--lock-fd',type=int);args=parser.parse_args();out=args.out.resolve()
    if args.action=='prepare':freeze(args.queue.resolve(),out)
    elif args.action=='worker':worker(out,args.lock_fd)
    else:execute_queue(out)
