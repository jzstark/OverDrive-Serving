"""Bounded actual GPU queries for the frozen P2 source-profile transfer test."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean,median
import subprocess
import sys
import time

from run_structure_cpu import ROOT,save,sha
from planner_v0_core import Candidate,search as greedy
from interaction_search import search as joint,conservative
from interaction_replay import smac_search
from run_structure_service_cpu import phase_cost,CADENCES,RULES
from structure_service_model import phase_stream,coverage
from toolbox_supervisor import run

RUN=ROOT/'runs/streaming/structure_p2_20261111'
FIND=ROOT/'findings/streaming/structure_p2_20261111'
RAW=ROOT/'runs/streaming/flashdrive_phases_20261028/raw/raw.pt'
CACHE=ROOT/'runs/streaming/flashdrive_followup_20261030/diagnostic_cache'
PYTHON=ROOT/'runs/streaming/flashdrive_source_26265174/.venv/bin/python'
MODEL=ROOT/'runs/streaming/flashdrive_source_26265174'
METHODS=['reuse','joint','coordinate_forward','smac']
PROTOCOL='v1'


def execution_gate(meta,returncode,protocol):
    if returncode!=0:raise RuntimeError('GPU worker exited unsuccessfully')
    if meta['threads']!=24 or meta['interop_threads']!=24:raise RuntimeError('thread identity mismatch')
    if meta['changed_launches'] or meta['added_launches']:raise RuntimeError('backend identity changed')
    if not meta['completed']:raise RuntimeError('effective history or execution identity failed')
    if protocol=='v1' and not meta['self_numeric_pass']:raise RuntimeError('reference self-replay failed')
    return bool(meta['numeric_pass'])


def simulate(rule,c):
    rows=phase_stream(300,29,c['P'],c['A'],c['G'],CADENCES[rule])
    return coverage([(r['source_ms'],r['publish_ms']) for r in rows if r['generated']],8700,400,1000)


def transfer_live(source,query,budget=5):
    """P1c fixed source-cost model and median target/source cost-ratio update."""
    fallback=mean(r['service_ns']/1e6 for d in source.values() for r in d['rows'] if not r['generated'])
    costs={k:phase_cost(d,fallback) for k,d in source.items()}
    predicted={k:simulate(k,c) for k,c in costs.items()};initial=dict(predicted)
    observed={};ratios={};decisions=[]
    for step in range(min(budget,len(RULES))):
        key=max((k for k in RULES if k not in observed),key=lambda k:predicted[k])
        row=query(key,0);observed[key]=row
        for stage,value in row['stages'].items():
            if costs[key][stage]>0:ratios.setdefault(stage,[]).append(value/costs[key][stage])
        decisions.append(dict(key=key,predicted_coverage=predicted[key],actual_coverage=1-row['loss']/100,
                              qualified=row['qualified'],ratios={k:median(v) for k,v in ratios.items()}))
        for k in RULES:
            if k not in observed:predicted[k]=simulate(k,{s:v*median(ratios.get(s,[1])) for s,v in costs[k].items()})
    return dict(initial_predictions=initial,decisions=decisions)


def measurement(folder,key,deadline):
    if time.time()+30>=deadline:raise RuntimeError('campaign budget exhausted')
    if shutil.disk_usage(RUN).free<25*2**30:raise RuntimeError('disk reserve')
    cache=RUN/'query_cache';assert not cache.exists()
    began=time.time();shutil.copytree(CACHE,cache)
    env=dict(HF_HUB_OFFLINE='1',HF_HUB_CACHE=str(ROOT/'runs/streaming/flashdrive_weights_20261027'),
        TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),TRITON_CACHE_DIR=str(cache/'triton'),
        MAX_JOBS='4',OMP_NUM_THREADS='24',MKL_NUM_THREADS='24',OPENBLAS_NUM_THREADS='1',PATH=str(PYTHON.parent)+os.pathsep+os.environ['PATH'],PYTHONDONTWRITEBYTECODE='1')
    command=[str(PYTHON),str(RUN/'source/structure_p2_worker.py'),'--source',str(MODEL),'--raw',str(RAW),
             '--out',str(folder),'--stride','3','--rule',key]
    supervise=folder.with_name(folder.name+'_supervisor')
    save(RUN/'active.json',dict(query=str(folder),key=key,started_epoch=began,deadline=deadline,supervisor=str(supervise)))
    run([dict(name='query',command=command,cwd=str(ROOT),env=env,timeout_s=600)],supervise,deadline-time.time())
    finish=json.loads((supervise/'finished.json').read_text())
    if not (folder/'complete.json').exists():raise RuntimeError('GPU query failed: '+str(supervise))
    meta=json.loads((folder/'complete.json').read_text())
    qualified=execution_gate(meta,finish['records'][0]['returncode'],PROTOCOL)
    refs=json.loads((folder/'full_references.json').read_text())['self_checks']
    repeatability=dict(passed=meta['self_numeric_pass'],targets=len(refs),
        failures={k:v for k,v in refs.items() if not v['pass']},max_xy_m=max(v['max_xy_m'] for v in refs.values()))
    data=json.loads((folder/(key+'.json')).read_text());summary=data['summary']
    if len(data['rows'])!=29 or summary['period_ms']!=300:raise RuntimeError('wrong source stream')
    shutil.rmtree(cache)
    plain=[r['service_ns']/1e6 for r in data['rows'] if not r['generated']]
    stages=dict(P=mean(r['prepare_ns']/1e6 for r in data['rows']))
    if plain:
        stages['A']=mean(plain)
        generated=[r['service_ns']/1e6 for r in data['rows'] if r['generated']]
        if generated:stages['G']=max(0,mean(generated)-stages['A'])
    # With every output generated, A and G are not separately identifiable.
    result=dict(loss=100*(1-summary['budgets']['400']['after_1s']),
        qualified=qualified,exact=summary['equivalence_pass'],protocol=PROTOCOL,reference_repeatability=repeatability,
        cost_s=time.time()-began,process_s=finish['records'][0]['wall_s'],stages=stages,
        observation=str(folder/(key+'.json')),observation_sha256=sha(folder/(key+'.json')),
        summary=summary,returncode=finish['records'][0]['returncode'])
    save(folder/'query_result.json',result)
    print('QUERY_COMPLETE',folder,key,'qualified',qualified,'reference_repeatable',repeatability['passed'],flush=True)
    return result


def one_search(method,seed,deadline):
    folder=RUN/f'{seed}_{method}';folder.mkdir()
    source={k:json.loads((ROOT/f'runs/streaming/continuous_service_20261105/paired/stream{seed}/2_{k}.json').read_text()) for k in RULES}
    old=min(RULES,key=lambda k:-source[k]['summary']['budgets']['400']['after_1s'])
    candidates=[Candidate(k,(k,),'frozen_flashdrive',False) for k in RULES]
    catalog=dict(candidates=[dict(key=k,values=[k]) for k in RULES],axes=dict(rule=[old]+[k for k in RULES if k!=old]),reference=old,rejected=[])
    class Oracle:
        def __init__(self):self.trace=[];self.base=100.;self.counts={}
        def __call__(self,key,repeat):
            if len(self.trace)>=5 or repeat!=self.counts.get(key,0):raise RuntimeError('query/repeat budget mismatch')
            r=measurement(folder/f'query_{len(self.trace):02d}',key,deadline)
            self.counts[key]=repeat+1;self.trace.append(dict(key=key,repeat=repeat,**r))
            if len(self.trace)==1:self.base=max(r['loss'],1e-6)
            save(folder/'trace.json',self.trace)
            return r
    oracle=Oracle();extra={};began=time.time()
    if method=='reuse':extra=transfer_live(source,oracle)
    elif method=='joint':extra=joint(candidates,old,5,oracle,seed=seed)
    elif method=='smac':extra=smac_search(dict(catalog=catalog),oracle,5,seed,folder/'smac')
    else:
        def query(k):
            r=oracle(k,0);return r['loss'] if r['qualified'] else float('inf')
        greedy(candidates,old,[[0]],5,query,'coordinate_forward',seed)
    observations={}
    for r in oracle.trace:observations.setdefault(r['key'],[]).append(r)
    eligible=[k for k,rs in observations.items() if all(r['qualified'] for r in rs)]
    selected=min(eligible,key=lambda k:conservative(observations[k])) if eligible else None
    save(folder/'selected.json',dict(key=selected,source_best=old,source_queries=5,search_s=time.time()-began))
    confirmation=measurement(folder/'confirmation',selected,deadline) if selected else None
    result=dict(method=method,seed=seed,source_best=old,source_queries=5,selected=selected,trace=oracle.trace,
                query_s=sum(r['cost_s'] for r in oracle.trace),confirmation=confirmation,extra=extra)
    save(folder/'result.json',result);return result


def main():
    global RUN,FIND,PROTOCOL
    parser=argparse.ArgumentParser();parser.add_argument('--resume-binding',action='store_true')
    parser.add_argument('--resume-v2',action='store_true');args=parser.parse_args()
    assert not (args.resume_binding and args.resume_v2)
    if args.resume_v2:
        old_run=RUN;old_find=FIND
        previous=json.loads((old_run/'complete.json').read_text())
        assert previous['status']=='incomplete' and 'reference self-replay failed' in previous['error']
        assert [(r['seed'],r['method']) for r in previous['searches']]==[(0,'reuse'),(0,'joint')]
        RUN=old_run.with_name(old_run.name+'_v2');FIND=old_find.with_name(old_find.name+'_v2');PROTOCOL='v2'
        RUN.mkdir(exist_ok=False);FIND.mkdir(exist_ok=False)
        shutil.copytree(old_run/'source',RUN/'source')
        snapshot=RUN/'controller';snapshot.mkdir()
        for name in ('structure_p2_live.py','report_structure_p2.py','test_structure_p2.py'):
            shutil.copy2(ROOT/'scripts/streaming'/name,snapshot/name)
        protocol=ROOT/'findings/streaming/structure_p2_v2_protocol_20261111.md'
        shutil.copy2(protocol,snapshot/'protocol.md')
        frozen=dict(protocol='v2',prior_run=str(old_run),prior_complete_sha256=sha(old_run/'complete.json'),
            protocol_sha256=sha(protocol),controller_sources={p.name:sha(p) for p in snapshot.iterdir()},
            worker_sources={p.name:sha(p) for p in (RUN/'source').glob('*.py')})
        assert frozen['worker_sources']==json.loads((old_run/'freeze.json').read_text())['worker_sources']
        save(RUN/'freeze.json',frozen);save(FIND/'freeze.json',frozen)
        results=previous['searches'];error=None;began=time.time()
        previous_active=previous['wall_s'];prior=previous['preflight_s']
        deadline=began+21600-previous_active-prior
        save(FIND/'results.json',dict(status='running',searches=results,error=None))
    elif args.resume_binding:
        previous=json.loads((RUN/'complete.json').read_text())
        assert previous['status']=='incomplete' and 'FileExistsError' in previous['error']
        assert len(previous['searches'])==1 and previous['searches'][0]['method']=='reuse'
        (RUN/'0_joint').rmdir()
        save(RUN/'binding_pause_result.json',previous)
        snapshot=RUN/'binding_source';snapshot.mkdir()
        shutil.copy2(Path(__file__),snapshot/Path(__file__).name)
        shutil.copy2(ROOT/'findings/streaming/structure_p2_protocol_20261111.md',snapshot/'protocol.md')
        save(RUN/'binding_resume.json',dict(epoch=time.time(),controller_sha256=sha(Path(__file__)),
            reason='Align SMAC default with source-best reference before first SMAC query; completed reuse search retained'))
        results=previous['searches'];error=None;began=time.time()
        prior=previous['preflight_s'];previous_active=previous['wall_s']
        deadline=json.loads((RUN/'active.json').read_text())['deadline']
    else:
        RUN.mkdir(parents=True,exist_ok=False);FIND.mkdir(parents=True,exist_ok=False)
        source=RUN/'source';source.mkdir()
        for p in (ROOT/'scripts/streaming').glob('*.py'):shutil.copy2(p,source/p.name)
        paths=[ROOT/'findings/streaming/structure_p2_protocol_20261111.md',RAW,RAW.parent/'complete.json']
        for seed in range(3):paths += [ROOT/f'runs/streaming/continuous_service_20261105/paired/stream{seed}/2_{k}.json' for k in RULES]
        frozen=dict(sources={str(p.relative_to(ROOT)):sha(p) for p in paths},
            worker_sources={p.name:sha(p) for p in source.glob('*.py')},
            cache_files={str(p.relative_to(CACHE)):sha(p) for p in CACHE.rglob('*') if p.is_file()},
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True),
            git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            methods=METHODS,period_ms=300,budget_ms=400,max_queries=5,seeds=[0,1,2])
        save(RUN/'freeze.json',frozen);save(FIND/'freeze.json',frozen)
        prior=json.loads((ROOT/'runs/streaming/structure_p2_preflight_20261111/preflight_failure.json').read_text())['spent_s']
        results=[];error=None;previous_active=0.;began=time.time();deadline=began+21600-prior
    try:
        for seed in range(3):
            order=METHODS[seed:]+METHODS[:seed]
            for method in order:
                if any(r['seed']==seed and r['method']==method for r in results):continue
                result=one_search(method,seed,deadline);results.append(result)
                save(RUN/'progress.json',dict(completed_searches=len(results),last=[seed,method],elapsed_s=time.time()-began))
                save(FIND/'results.json',dict(searches=results,status='running',error=None))
                print('SEARCH_COMPLETE',seed,method,result['selected'],result['query_s'],flush=True)
                subprocess.run([sys.executable,str(ROOT/'scripts/streaming/report_structure_p2.py'),'--run',str(RUN),'--find',str(FIND)],cwd=ROOT,check=True)
    except Exception as exc:error=repr(exc)
    value=dict(status='complete' if len(results)==12 else 'incomplete',searches=results,error=error,wall_s=previous_active+time.time()-began,preflight_s=prior)
    save(RUN/'complete.json',value);save(FIND/'results.json',value)
    save(RUN/'queue_state.json',dict(status=value['status'],error=error,finished_epoch=time.time()))
    subprocess.run([sys.executable,str(ROOT/'scripts/streaming/report_structure_p2.py'),'--run',str(RUN),'--find',str(FIND)],cwd=ROOT,check=True)
    print('P2_FINISHED',value['status'],error,flush=True)
    if error:raise RuntimeError(error)

if __name__=='__main__':main()
