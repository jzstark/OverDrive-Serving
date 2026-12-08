"""Bounded B1 jobs; refresh durable report after every process, stop on gate failure."""
import json
import os
from pathlib import Path
import shutil
import time
from statistics import mean
from run_structure_cpu import ROOT,save,sha
from toolbox_supervisor import run
from structure_p2_live import execution_gate

RUN=ROOT/'runs/streaming/baseline_b1_20261111'
OUT=ROOT/'findings/streaming/baseline_b1_20261111'
MODEL=ROOT/'runs/streaming/flashdrive_source_26265174'
PYTHON=MODEL/'.venv/bin/python'
RAW=Path('/media/stark/Database/AIFB-lab-wo-code/overdrive_data/streaming_capacity_20261107/raw/raw.pt')
CACHE=ROOT/'runs/streaming/history_retention_20261107/cache'
VARIANTS=['upstream_serial','repaired_serial','repaired_pipe','every2','ingest_first']


def report(result):
    save(OUT/'results.json',result)
    lines=['# B1完整服务与流水归因','',f"状态：{result['status']}；累计活动 {result['wall_s']:.1f}s。",'',
        '|块|路径|执行门|输出/89|400ms%|500ms%|排空ms|准备均值ms|模型均值ms|',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for r in result['runs']:
        s=r['summary']
        lines.append(f"|{r['block']}|{r['variant']}|{r['qualified']}|{s['outputs']}/89|{100*s['budgets']['400']['after_1s']:.2f}|{100*s['budgets']['500']['after_1s']:.2f}|{s['drain_ms']:.1f}|{r['prepare_ms']:.1f}|{r['model_ms']:.1f}|")
    if 'error' in result:lines+=['',result['error']]
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    RUN.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
    source=RUN/'source';source.mkdir()
    for p in (ROOT/'scripts/streaming').glob('*.py'):shutil.copy2(p,source/p.name)
    save(RUN/'frozen.json',dict(protocol_sha256=sha(ROOT/'findings/streaming/baseline_b1_protocol_20261111.md'),
        sources={p.name:sha(p) for p in source.glob('*.py')},raw=str(RAW),raw_sha256=sha(RAW),
        cache_sources={str(p.relative_to(CACHE)):sha(p) for p in CACHE.rglob('*') if p.is_file()},
        upstream_sources={str(p.relative_to(MODEL)):sha(p) for p in (MODEL/'flashdrive').rglob('*.py')},
        input_entry_sha256=sha(MODEL/'scripts/infer.py'),variants=VARIANTS,blocks=5))
    began=time.monotonic();deadline=began+5400
    result=dict(status='running',runs=[],wall_s=0.)
    try:
        for block in range(5):
            for variant in VARIANTS[block:]+VARIANTS[:block]:
                if time.monotonic()+30>deadline:raise RuntimeError('B1 budget exhausted')
                name=f'{block}_{variant}';folder=RUN/name;cache=RUN/'active_cache'
                shutil.copytree(CACHE,cache)
                env=dict(HF_HUB_OFFLINE='1',HF_HUB_CACHE=str(ROOT/'runs/streaming/flashdrive_weights_20261027'),
                    TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),TRITON_CACHE_DIR=str(cache/'triton'),
                    MAX_JOBS='4',OMP_NUM_THREADS='24',MKL_NUM_THREADS='24',OPENBLAS_NUM_THREADS='1',
                    PYTHONDONTWRITEBYTECODE='1',PATH=str(PYTHON.parent)+os.pathsep+os.environ['PATH'])
                command=[str(PYTHON),str(source/'baseline_flashdrive_worker.py'),'--source',str(MODEL),
                    '--raw',str(RAW),'--out',str(folder),'--variant',variant]
                save(RUN/'active.json',dict(name=name,started_epoch=time.time()))
                run([dict(name=name,command=command,cwd=str(ROOT),env=env,timeout_s=600)],
                    RUN/(name+'_supervisor'),deadline-time.monotonic())
                execution=json.loads((RUN/(name+'_supervisor')/'finished.json').read_text())['records'][0]
                if not (folder/'complete.json').exists():raise RuntimeError(f'{name}: worker failed ({execution})')
                meta=json.loads((folder/'complete.json').read_text())
                data=json.loads((folder/(variant+'.json')).read_text())
                qualified=execution_gate(meta,execution['returncode'],'v2')
                result['runs'].append(dict(block=block,variant=variant,qualified=qualified,
                    reference_repeatable=meta['self_numeric_pass'],summary=data['summary'],
                    prepare_ms=mean(r['prepare_ns']/1e6 for r in data['rows']),
                    model_ms=mean(r['service_ns']/1e6 for r in data['rows']),
                    process_s=execution['wall_s'],observation=str(folder/(variant+'.json')),
                    observation_sha256=sha(folder/(variant+'.json'))))
                result['wall_s']=time.monotonic()-began;report(result)
                shutil.rmtree(cache)
                print('B1_COMPLETE',name,'qualified',qualified,flush=True)
                if not qualified:raise RuntimeError(f'{name}: candidate execution gate failed; B1 stopped')
        result['status']='complete'
    except BaseException as error:
        result['status']='stopped';result['error']=repr(error);raise
    finally:
        result['wall_s']=time.monotonic()-began;report(result)
        save(RUN/'complete.json',result);(RUN/'active.json').unlink(missing_ok=True)

if __name__=='__main__':main()
