"""Paid process oracle shared by full-space controllers; no search policy."""
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time

from analyze_interaction_matrix import checks
from g0_full_space import bind, identity, native_start
from safeauto_mixed_census import ledger, read
from toolbox_supervisor import save
from driver_runtime import worker_environment


def assess(rows, reference):
    result = checks('safeauto', rows, reference)
    events = sorted({item['request'][1] for item in result['checks'] if not item['bounded']})
    return dict(qualified=not events, loss=statistics.mean(row['wall_ms'] for row in rows),
                event_ids=events, exact=result['exact'], checks=result)


def cleanup_group(process, timeout_s=5):
    """Clean only our session, even after its leader exits; bound reaping waits."""
    started = time.monotonic()
    deadline = started+max(0., timeout_s)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            remaining = max(0., deadline-time.monotonic())
            # Leave time to reap after SIGKILL if the leader ignores SIGTERM.
            wait_s = max(0., remaining-.05) if sig == signal.SIGTERM else remaining
            process.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            pass
    return dict(leader_reaped=process.poll() is not None,
                wall_s=time.monotonic()-started)


def worker_identity(process, started_epoch):
    """PID reuse can be distinguished by Linux boot identity and start ticks."""
    info = dict(worker_pid=process.pid, worker_pgid=process.pid,
                worker_start_epoch=started_epoch, worker_start_time_source='Popen launch wall clock',
                worker_proc_start_ticks=None, worker_boot_id=None)
    try:
        stat = Path(f'/proc/{process.pid}/stat').read_text()
        info['worker_proc_start_ticks'] = int(stat[stat.rfind(')')+2:].split()[19])
        info['worker_boot_id'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        info['worker_pgid'] = os.getpgid(process.pid)
    except (FileNotFoundError, ProcessLookupError):
        pass  # A very short CPU worker may already have exited.
    return info


def wait_for_gpu_idle(deadline, *, max_wait_s=30., poll_s=.5):
    """Observe only; never signal an unknown GPU process."""
    start = time.monotonic()
    stop = min(deadline, start+max_wait_s)
    samples = []
    consecutive = 0
    status = 'busy'
    while time.monotonic() < stop:
        try:
            result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid',
                '--format=csv,noheader,nounits'], capture_output=True, text=True,
                timeout=max(.001, min(15., stop-time.monotonic())), check=True)
        except (subprocess.SubprocessError, OSError) as error:
            status = 'budget_exhausted' if time.monotonic() >= deadline else 'probe_error'
            samples.append(dict(epoch=time.time(), error=f'{type(error).__name__}: {error}'))
            break
        pids = result.stdout.split()
        samples.append(dict(epoch=time.time(), pids=pids))
        consecutive = 0 if pids else consecutive+1
        if consecutive == 2:
            status = 'idle'
            break
        time.sleep(max(0., min(poll_s, stop-time.monotonic())))
    if status == 'busy' and time.monotonic() >= deadline:
        status = 'budget_exhausted'
    return dict(status=status, wall_s=time.monotonic()-start, samples=samples,
                consecutive_idle=consecutive, required_consecutive_idle=2)


class ProcessOracle:
    """Each controller owns its paid native anchor and output directory.

    The campaign must freeze and preflight source, weights and inputs before
    constructing this object. CPU native rejections are charged where found.
    A failed backend build is an observed candidate failure; missing artifacts,
    incomplete ledgers and native self-replay failures stop the campaign.
    """
    def __init__(self, *, root, spec, source_dir, python, job_timeout_s=900,
                 reserve_bytes=25*2**30, artifacts=None, idle_wait_s=30., idle_poll_s=.5):
        self.root, self.spec, self.source_dir = map(Path, (root, spec, source_dir))
        self.python, self.timeout = python, job_timeout_s
        self.reserve, self.artifacts = reserve_bytes, artifacts
        if idle_wait_s <= 0 or idle_poll_s <= 0:
            raise ValueError('positive idle wait and poll interval required')
        self.idle_wait_s, self.idle_poll_s = idle_wait_s, idle_poll_s
        self.ids = read(self.spec)['sample_ids']
        self.reference = None
        self.index = 0
        self.root.mkdir(parents=True, exist_ok=False)

    def __call__(self, candidate, remaining_s):
        start = time.monotonic()
        deadline = start+max(0., remaining_s)
        self.index += 1
        folder = self.root / f'q{self.index:04d}_{identity(candidate)[:12]}'
        receipt = dict(status='infrastructure_failure', qualified=False, loss=None,
                       output=str(folder), candidate=candidate)
        process = None
        try:
            binding = bind(candidate, spec=self.spec, out=folder, python=self.python,
                           source_dir=self.source_dir, artifacts=self.artifacts)
            save(folder.with_suffix('.binding.json'), binding)
            if binding['status'] == 'native_rejected':
                receipt.update(status='native_rejected', reasons=binding['reasons'])
            elif binding['status'] != 'bound_cpu':
                raise RuntimeError(f'incomplete binding: {binding}')
            else:
                is_native = candidate == native_start()
                if self.reference is None and not is_native:
                    raise RuntimeError('first execution must be the paid native anchor')
                if shutil.disk_usage(self.root).free < self.reserve:
                    raise RuntimeError('disk reserve reached')
                idle = wait_for_gpu_idle(deadline, max_wait_s=self.idle_wait_s,
                                         poll_s=self.idle_poll_s)
                receipt['gpu_idle_before'] = idle
                if idle['status'] == 'budget_exhausted':
                    receipt.update(status='budget_exhausted', reason='GPU idle wait consumed remaining budget')
                    return receipt
                if idle['status'] != 'idle':
                    raise RuntimeError('GPU not idle before launch: '+idle['status'])
                for path, content in binding['json_files'].items():
                    save(Path(path), content)
                worker_env=worker_environment()
                receipt['runtime_manifest']=worker_env.get('OVERDRIVE_RUNTIME_MANIFEST')
                cleanup_reserve_s = .1+self.idle_poll_s
                receipt['cleanup_reserve_s'] = cleanup_reserve_s
                allowance = min(self.timeout, remaining_s-(time.monotonic()-start)-cleanup_reserve_s)
                if allowance <= 0:
                    receipt.update(status='budget_exhausted', reason='insufficient remaining budget after idle wait and cleanup reserve')
                    return receipt
                with folder.with_suffix('.log').open('w') as log:
                    worker_started_epoch = time.time()
                    process = subprocess.Popen(binding['command'], stdout=log, stderr=subprocess.STDOUT,
                        cwd=self.root, start_new_session=True,
                        env=worker_env)
                    began = time.monotonic()
                    allowance = max(0., min(allowance, deadline-began-cleanup_reserve_s))
                    receipt.update(worker_identity(process, worker_started_epoch))
                    receipt.update(status='running', execution_allowance_s=allowance)
                    save(folder.with_suffix('.receipt.json'), receipt)
                    save(folder.with_suffix('.worker.json'), {key: value for key, value in receipt.items()
                         if key.startswith('worker_')})
                    while process.poll() is None:
                        save(self.root/'active.json', dict(query=self.index, pid=process.pid,
                             heartbeat_epoch=time.time(), output=str(folder), pgid=receipt['worker_pgid'],
                             worker_start_epoch=receipt['worker_start_epoch'],
                             worker_proc_start_ticks=receipt['worker_proc_start_ticks']))
                        if time.monotonic()-began >= allowance:
                            receipt.update(status='candidate_timeout', reason='paid execution time limit')
                            break
                        time.sleep(max(0., min(1., allowance-(time.monotonic()-began))))
                if receipt['status'] != 'candidate_timeout':
                    if process.returncode:
                        receipt.update(status='candidate_failed', returncode=process.returncode)
                    else:
                        rows, replay = ledger(folder, self.ids)
                        if any(row.get('graph_captures', 0) for row in rows):
                            raise RuntimeError('Graph capture included in measurement')
                        if is_native:
                            if not all(replay.values()):
                                raise RuntimeError('native self-replay mismatch')
                            if self.reference is None:
                                self.reference = rows
                        receipt.update(status='ok', replay=replay, **assess(rows, self.reference))
                if is_native and receipt['status'] != 'ok':
                    receipt.update(status='infrastructure_failure', reason='native anchor failed')
        except Exception as error:
            receipt.update(status='infrastructure_failure', qualified=False, loss=None,
                           reason=f'{type(error).__name__}: {error}')
        finally:
            if process is not None:
                try:
                    receipt['execution_status'] = receipt['status']
                    receipt['cleanup'] = cleanup_group(process, timeout_s=min(5., max(0., deadline-time.monotonic())))
                    idle = wait_for_gpu_idle(deadline, max_wait_s=self.idle_wait_s,
                                             poll_s=self.idle_poll_s)
                    receipt['gpu_idle_after'] = idle
                    if idle['status'] not in ('idle', 'budget_exhausted'):
                        receipt.update(status='infrastructure_failure', qualified=False, loss=None,
                                       reason='GPU not idle after owned cleanup: '+idle['status'])
                except Exception as error:
                    receipt.update(status='infrastructure_failure', qualified=False, loss=None,
                                   reason=f'cleanup: {type(error).__name__}: {error}')
            (self.root/'active.json').unlink(missing_ok=True)
            receipt['cost_s'] = time.monotonic()-start
            save(folder.with_suffix('.receipt.json'), receipt)
        return receipt
