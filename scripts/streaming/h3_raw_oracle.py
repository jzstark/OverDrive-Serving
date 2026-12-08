"""Paid single-process oracle using the frozen H3 raw-input worker."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import time

from g3_resume_search import read,save
from g3_full_space_oracle import cleanup_group,wait_for_gpu_idle,worker_identity
from h3_impromptu_domain import identity,native_failure,native_start
from h3_pilot import assess,measured
from h3_cache import cleanup_query_cache


class RawInputOracle:
    def __init__(self,root,*,spec,source_root,pythons,job_seconds=600,reserve_bytes=25*2**30):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        self.spec_path=Path(spec);self.spec=read(spec);self.source=Path(source_root)
        self.pythons=pythons;self.timeout=job_seconds;self.reserve=reserve_bytes
        self.reference=None;self.index=0

    def restore_native(self,path):
        rows=measured(Path(path),self.spec);check=assess(rows,rows)
        if not check['self_exact'] or not check['qualified']:raise ValueError('own paid native anchor failed replay/parser')
        self.reference=rows

    def __call__(self,candidate,remaining_s):
        start=time.monotonic();deadline=start+max(0.,remaining_s);self.index+=1
        folder=self.root/f'q{self.index:04d}_{identity(candidate)[:12]}'
        receipt_path=folder.with_suffix('.receipt.json')
        row=dict(candidate=deepcopy(candidate),output=str(folder),status='infrastructure_failure',qualified=False,
                 loss=None,event_sample_ids=None,expected_native_failure=native_failure(candidate))
        process=None;cache=self.root/'cache'/folder.name
        try:
            if shutil.disk_usage(self.root).free<self.reserve:raise RuntimeError('disk reserve')
            idle=wait_for_gpu_idle(deadline)
            row['gpu_idle_before']=idle
            if idle['status']!='idle':raise RuntimeError('GPU not idle: '+idle['status'])
            config=folder.with_suffix('.candidate.json');save(config,candidate)
            command=[self.pythons[candidate['family']],str(self.source/'scripts/streaming/h3_impromptu_worker.py'),
                     '--spec',str(self.spec_path),'--candidate',str(config),'--out',str(folder)]
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(self.source)+':'+str(self.source/'scripts/streaming'),
                VLLM_USE_V1='1',VLLM_CACHE_ROOT=str(cache/'vllm'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),TRITON_CACHE_DIR=str(cache/'triton'))
            save(folder.with_suffix('.binding.json'),dict(command=command,candidate=candidate))
            worker_deadline=min(deadline,start+self.timeout)
            if worker_deadline-time.monotonic()<=5:raise RuntimeError('insufficient worker cleanup reserve')
            with folder.with_suffix('.log').open('x') as log:
                epoch=time.time();process=subprocess.Popen(command,cwd=str(self.root),env=env,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row.update(worker_identity(process,epoch));row['status']='running'
                save(folder.with_suffix('.worker.json'),{k:v for k,v in row.items() if k.startswith('worker_')})
                save(receipt_path,row)
                while process.poll() is None:
                    save(self.root/'active.json',dict(pid=process.pid,pgid=row['worker_pgid'],
                        worker_proc_start_ticks=row['worker_proc_start_ticks'],heartbeat_epoch=time.time(),output=str(folder)))
                    if time.monotonic()>=worker_deadline-5:
                        row['status']='candidate_timeout';break
                    time.sleep(max(0.,min(.5,worker_deadline-5-time.monotonic())))
            if row['status']!='candidate_timeout':
                row['returncode']=process.returncode
                if process.returncode:
                    row['status']='candidate_failed'
                    rejection=folder/'native_rejection.json'
                    if row['expected_native_failure'] and rejection.exists() and read(rejection)==dict(reason=row['expected_native_failure'],gpu_initialized=False):
                        row['status']='native_rejected'
                else:
                    if row['expected_native_failure']:raise ValueError('native invalid arguments did not reject')
                    rows=measured(folder,self.spec)
                    if self.reference is None:
                        if candidate!=native_start():raise ValueError('own paid HF native must execute first')
                        native_check=assess(rows,rows)
                        if not native_check['self_exact'] or not native_check['qualified']:raise ValueError('native replay/parser failure')
                        self.reference=rows
                    check=assess(rows,self.reference)
                    row.update(check,status='ok',loss=check['loss_ms'])
                    if candidate==native_start() and not check['self_exact']:raise ValueError('native self-replay mismatch')
            if candidate==native_start() and row['status']!='ok':
                row.update(status='infrastructure_failure',reason='native anchor failed')
        except Exception as exc:
            row.update(status='infrastructure_failure',qualified=False,loss=None,reason=f'{type(exc).__name__}: {exc}')
        finally:
            row['execution_status']=row['status']
            try:
                if process is not None:
                    row['cleanup']=cleanup_group(process,timeout_s=min(5.,max(0.,deadline-time.monotonic())))
                    idle=wait_for_gpu_idle(deadline)
                    row['gpu_idle_after']=idle
                    if idle['status'] not in ('idle','budget_exhausted'):
                        row.update(status='infrastructure_failure',qualified=False,loss=None,reason='GPU not idle after cleanup')
                    row['cache_cleanup']=cleanup_query_cache(self.root,cache,worker_exited=process.poll() is not None,
                                                             gpu_idle=idle['status']=='idle')
            except Exception as exc:
                row.update(status='infrastructure_failure',qualified=False,loss=None,reason=f'cleanup: {type(exc).__name__}: {exc}')
            (self.root/'active.json').unlink(missing_ok=True)
            row['cost_s']=time.monotonic()-start
            save(receipt_path,row)
        return row
