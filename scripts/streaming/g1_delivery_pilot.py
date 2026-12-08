"""Registered bounded G1 wiring pilot; no profiling hooks or search."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time
from safeauto_mixed_census import read, sha, ledger
from analyze_interaction_matrix import checks
from toolbox_supervisor import save

ROOT=Path(__file__).resolve().parents[2]
PYTHON='/home/stark/Tools/anaconda3/envs/safeauto/bin/python'


def configurations():
    configs=[dict(name='native',precision='fp16',execution='eager',scale=False,reuse=False)]
    for precision, modes in [('fp16',[('eager',False),('eager',True),('graph',True)]),
                             ('nf4',[('eager',False),('graph',True)]),
                             ('mixed',[(m,s) for m in ('eager','static','graph') for s in (False,True)])]:
        configs += [dict(name=f'{precision}_{mode}_s{int(scale)}',precision=precision,
                         execution=mode,scale=scale,reuse=True) for mode,scale in modes]
    return configs


def prepare(out):
    out.mkdir(parents=True,exist_ok=False); (out/'source').mkdir()
    for path in (ROOT/'scripts/streaming').glob('*.py'):
        shutil.copy2(path,out/'source'/path.name)
    spec=read(ROOT/'runs/streaming/toolbox_20261030/safeauto_spec.json')
    spec['sample_ids']=['0','3','6']; save(out/'spec.json',spec)
    prior=ROOT/'runs/streaming/safeauto_mixed_census_20261112_v2_final'
    for name,choices in [('fp16',['fp16']*32),('nf4',['nf4']*32),('mixed',read(prior/'mixed_choices.json'))]:
        save(out/(name+'_choices.json'),choices)
    bridge=ROOT/'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so'
    jobs=[]; configs=configurations()
    for block in (0,1):
        ordered=configs if block==0 else [configs[0]]+list(reversed(configs[1:]))
        for config in ordered:
            name=f'b{block}_{config["name"]}'
            cmd=[PYTHON,str(out/'source/safeauto_delivery_worker.py'),'--spec',str(out/'spec.json'),
                 '--out',str(out/name),'--options',json.dumps(['feature_reuse','prefix_kv'] if config['reuse'] else []),
                 '--layer-choices',str(out/(config['precision']+'_choices.json')),
                 '--request-video','--warm-all','--bnb-stream-bridge',str(bridge)]
            if config['execution']!='eager':cmd += ['--decode-execution',config['execution']]
            if config['scale']:cmd += ['--precompute-quant-scales']
            jobs.append(dict(name=name,block=block,config=config,command=cmd,timeout_s=240))
    save(out/'jobs.json',jobs)
    old=read(prior/'frozen.json'); pending=old['pending_files']
    # Reuse prior fully hashed model identity only when size, mtime and real path still match.
    for path,info in pending.items():
        p=Path(path); st=p.stat()
        if st.st_size!=info['bytes'] or st.st_mtime_ns!=info['mtime_ns'] or str(p.resolve())!=info.get('resolved_path',str(p.resolve())):
            raise ValueError('prior identity changed: '+path)
    weight_hashes = {p:h for p,h in old['sha256'].items() if str(spec['model_path']) in p}
    if not any(Path(p).suffix in ('.bin','.safetensors') for p in weight_hashes):
        raise ValueError('missing prior LM weight identity')
    for path,digest in weight_hashes.items():
        if sha(path)!=digest:raise ValueError('LM identity changed: '+path)
    for path,digest in old['upstream_python_sha256'].items():
        if sha(path)!=digest:raise ValueError('upstream source changed: '+path)
    for path,info in spec['video_files'].items():
        if sha(Path(spec['upstream'])/path)!=info['sha256']:raise ValueError('input changed')
    if sha(spec['conversation'])!=spec['conversation_sha256']:raise ValueError('conversation changed')
    frozen=dict(protocol='G1 delivery wiring v1',budget_s=3600,configs=12,blocks=2,
        objective='Unprofiled complete three-question delivery wiring; not formal search or qualification',
        graph='fixed capacity 2048; valid_length remains supported but is not tested in this pilot',
        identity_reuse=dict(prior_freeze=str(prior/'frozen.json'),sha256=sha(prior/'frozen.json'),
                           preflight_sha256=sha(prior/'preflight.json'),size_mtime_realpaths_rechecked=True, lm_hashes_rechecked=weight_hashes),
        stop='native self replay, infrastructure, measured capture, disk reserve or deadline failure stops queue; candidate quality events recorded without widening gate',
        quality='existing contract: pixels/RNG identical, first two questions tokens identical, parsed Speed/Course max deviation <=0.5; strict tokens also reported',
        comparison='same block native; same precision eager scale-off; scale also compared within execution',
        source_sha256={str(p):sha(p) for p in (out/'source').glob('*.py')},
        inputs_sha256={str(p):sha(p) for p in list(out.glob('*choices.json'))+[out/'jobs.json',out/'spec.json',bridge]},
        prepared_epoch=time.time())
    save(out/'frozen.json',frozen)


def check_idle():
    p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                     capture_output=True,text=True,check=True,timeout=15)
    if p.stdout.strip():raise RuntimeError('GPU compute already active: '+p.stdout)


def analyze(out, progress):
    data={}; rows=[]
    for job in read(out/'jobs.json'):
        if not any(p['name']==job['name'] and p['status']=='ok' for p in progress):continue
        records,repeated=ledger(out/job['name'],['0','3','6'])
        data[job['name']]=records
        row=dict(name=job['name'],block=job['block'],config=job['config'],
                 mean_ms=statistics.mean(r['wall_ms'] for r in records),self_replay=repeated,
                 load=read(out/job['name']/'complete.json'),
                 measured_captures=sum(r.get('graph_captures',0) for r in records))
        for filename in ('static_decode.json','quant_scale_precompute.json','loaded_memory.json'):
            if (out/job['name']/filename).exists():row[filename]=read(out/job['name']/filename)
        rows.append(row)
    for row in rows:
        prefix=f'b{row["block"]}_'; config=row['config']; name=row['name']
        comparisons=dict(native=prefix+'native',same_precision_eager=prefix+config['precision']+'_eager_s0',
                         same_execution_scale_off=prefix+config['precision']+'_'+config['execution']+'_s0')
        row['comparisons']={label:checks('safeauto',data[name],data[target])
                            for label,target in comparisons.items() if target in data}
    summary=dict(rows=rows,completed=len(rows),expected=24,process_cost_s=sum(p['wall_s'] for p in progress))
    save(out/'summary.json',summary)
    lines=['# G1 delivery pilot','',f'{len(rows)}/24 processes complete. Development inputs 0/3/6; two repeats each.','',
           '| Block/config | Request ms | Native exact/bounded | Eager exact/bounded |','|---|---:|---|---|']
    for row in rows:
        pair=lambda label: '/'.join(str(row['comparisons'].get(label,{}).get(k,'—')) for k in ('exact','bounded'))
        lines.append(f'| {row["name"]} | {row["mean_ms"]:.2f} | {pair("native")} | {pair("same_precision_eager")} |')
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return summary


def run(out):
    start=time.monotonic(); progress=[]; status='stopped'; reason=None; process=None
    frozen=read(out/'frozen.json'); deadline=start+frozen['budget_s']
    try:
        for path,digest in {**frozen['source_sha256'],**frozen['inputs_sha256']}.items():
            if sha(path)!=digest:raise ValueError('frozen source/input changed: '+path)
        for job in read(out/'jobs.json'):
            if deadline-time.monotonic()<job['timeout_s']+15:raise RuntimeError('remaining budget below next process allowance')
            if shutil.disk_usage(out).free<25*2**30:raise RuntimeError('disk reserve')
            check_idle(); began=time.monotonic(); row=dict(name=job['name'],started_epoch=time.time())
            try:
                with (out/(job['name']+'.log')).open('w') as log:
                    process=subprocess.Popen(job['command'],stdout=log,stderr=subprocess.STDOUT,
                        cwd=str(out),env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
                            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                            LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib'),start_new_session=True)
                    while process.poll() is None:
                        save(out/'active.json',dict(name=job['name'],pid=process.pid,heartbeat_epoch=time.time()))
                        if time.monotonic()-began>job['timeout_s'] or time.monotonic()>deadline:
                            os.killpg(process.pid,signal.SIGTERM)
                            try:process.wait(timeout=5)
                            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                            raise RuntimeError('process/campaign timeout')
                        time.sleep(2)
                if process.returncode:raise RuntimeError(f'worker exit {process.returncode}')
                records,replayed=ledger(out/job['name'],['0','3','6'])
                if job['config']['name']=='native' and not all(replayed.values()):raise RuntimeError('native self replay failed')
                if any(r.get('graph_captures',0) for r in records):raise RuntimeError('measured graph capture')
                row['status']='ok'
            except Exception as error:
                row.update(status='failed',reason=repr(error));raise
            finally:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                row['wall_s']=time.monotonic()-began;progress.append(row);save(out/'progress.json',progress)
                (out/'active.json').unlink(missing_ok=True)
        status='complete'
    except Exception as error:reason=repr(error)
    finally:
        try:analyze(out,progress)
        except Exception as error:status='stopped';reason='analysis: '+repr(error)
        wall=time.monotonic()-start
        if wall>frozen['budget_s']:status='stopped';reason='campaign budget exceeded'
        save(out/'finished.json',dict(status=status,reason=reason,wall_s=wall,finished_epoch=time.time(),completed=sum(p['status']=='ok' for p in progress)))
        with (out/'report.md').open('a') as stream:stream.write(f'\nStatus: {status}; reason: {reason}; full campaign wall: {wall:.2f}s.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','analyze']);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve()
    if args.mode=='prepare':prepare(out)
    elif args.mode=='run':run(out)
    else:analyze(out,read(out/'progress.json'))
