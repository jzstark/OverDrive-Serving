"""Execute frozen search queries on the GPU rather than reading a loss table."""
import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import shutil
from statistics import mean
import time

from analyze_interaction_matrix import measured, checks
from interaction_search import search, conservative
from planner_v0_core import Candidate, search as greedy
from safeauto_certificate_batch import sha
from search_space_batch import ROOT, snapshot
from toolbox_supervisor import run, save


def read(path): return json.loads(path.read_text())


def make_job(original, root, folder, part):
    job = copy.deepcopy(original)
    old = root/job['name']
    job['name'] = folder.name
    job['command'] = [str(folder) if x == str(old) else x for x in job['command']]
    if part == 'impromptu':
        old_source = root/'source_impromptu'
        fresh_source = root/'fresh_condition/source'
        job['command'] = [x.replace(str(old_source), str(fresh_source)) for x in job['command']]
        job['command'].append('--fresh-input-blocks')
        job['env'] = {k: v.replace(str(root/'impromptu_cache'), str(folder.parent/'cache')).replace(str(old_source), str(fresh_source))
                      for k, v in job['env'].items()}
    return job


def execute_search(root, out, part, method, seed, deadline):
    folder = out/f'{part}_{method}_{seed}'
    if folder.exists():
        assert (folder/'resume_search.json').exists() and not (folder/'result.json').exists()
    else: folder.mkdir()
    catalog = read(root/(part+'_space.json'))
    candidates = [Candidate(c['key'], tuple(c['values']), c['key'], False)
                  for c in catalog['candidates']]
    reference = catalog['reference']
    jobs = {j['name'].removeprefix(part+'_b0_'): j
            for j in read(root/(part+'_jobs.json')) if j['name'].startswith(part+'_b0_')}
    saved = read(folder/'trace.json') if (folder/'trace.json').exists() else []
    prior_s = read(folder/'resume_search.json')['previous_active_s'] if saved else 0
    trace = []; observations = defaultdict(list); native = None
    start = time.time()

    def measure(key, name):
        target = folder/name
        job = make_job(jobs[key], root, target, part)
        assert time.time() < deadline
        run([job], folder/(name+'_supervisor'), deadline-time.time())
        finished = read(folder/(name+'_supervisor/finished.json'))
        assert finished['all_ok'], finished
        data = measured(part, target)
        if part == 'impromptu':
            assert all(r['cached_tokens'] == 0 for r in data if r['index'] == 0)
        record = target/('evaluation/records.json' if part == 'minddrive' else 'records.json')
        return data, dict(key=key, loss=mean(r['wall_ms'] for r in data),
            cost_s=finished['records'][0]['wall_s'], record=str(record), record_sha256=sha(record))

    def query(key, repeat):
        nonlocal native
        if len(trace)<len(saved):
            row=dict(saved[len(trace)])
            assert (row['key'],row['repeat'])==(key,repeat)
            assert sha(Path(row['record']))==row['record_sha256']
            data=measured(part,folder/('query_%02d'%len(trace)))
        else:
            data, row = measure(key, 'query_%02d'%len(trace))
        if native is None:
            assert key == reference and repeat == 0
            native = data
        gate = checks(part, data, native)
        row.update(repeat=repeat, qualified=gate['bounded'], exact=gate['exact'])
        save(folder/('query_%02d_gate.json'%len(trace)), gate)
        trace.append(row); observations[key].append(row)
        if len(trace)>=len(saved):save(folder/'trace.json', trace)
        # The frozen controller owns key/repeat/reason in its internal trace.
        return {k:row[k] for k in ('loss','qualified','cost_s')}

    if method == 'joint':
        search(candidates, reference, 8, query, seed=seed)
    elif method == 'fixed':
        query(reference, 0)
        target = tuple(v[-1] for v in catalog['axes'].values())
        key = min(candidates, key=lambda c: sum(a != b for a,b in zip(c.values, target))).key
        if key != reference: query(key, 0)
    else:
        def score(key):
            row = query(key, 0)
            return row['loss'] if row['qualified'] else float('inf')
        greedy(candidates, reference, [[i] for i in range(len(candidates[0].values))],
               8, score, method, seed)
    eligible = [k for k, rows in observations.items() if all(r['qualified'] for r in rows)]
    selected = min(eligible, key=lambda k: conservative(observations[k])) if eligible else reference
    search_s = prior_s+time.time()-start
    save(folder/'selected.json', dict(key=selected, epoch=time.time(), search_s=search_s))
    data, confirmation = measure(selected, 'confirmation')
    confirmation.update(checks(part, data, native))
    result = dict(part=part, method=method, seed=seed, selected=selected, trace=trace,
        queries=len(trace), query_s=sum(r['cost_s'] for r in trace), search_s=search_s,
        native_ms=trace[0]['loss'], confirmation=confirmation)
    cache = folder/'cache'
    if cache.exists():
        before = time.time(); files = [p for p in cache.rglob('*') if p.is_file()]
        result['cache_cleanup'] = dict(path=str(cache), files=len(files), bytes=sum(p.stat().st_size for p in files))
        shutil.rmtree(cache)
        result['cache_cleanup']['wall_s'] = time.time()-before
    save(folder/'result.json', result)
    return result


def report(out, results, error):
    value = dict(status='complete' if len(results) == 18 else 'incomplete',
                 searches=results, error=error, agent_calls=0)
    save(out/'result.json', value)
    destination = ROOT/'findings/streaming/interaction_live_search_20261104'
    save(destination.with_suffix('.json'), value)
    lines = ['# 冻结方法的实际在线GPU搜索', '',
        '每笔查询实际运行后才决定下一笔。原工具、算法和开发门不变；Impromptu为清缓存条件。两种子是两次实际搜索，所选配置均另进程确认。', '',
        '|模型|方法|种子|查询|搜索秒|确认秒|原生ms|确认ms|开发门|选择|',
        '|---|---|---:|---:|---:|---:|---:|---:|---|---|']
    for r in results:
        c=r['confirmation']
        lines.append('|%s|%s|%d|%d|%.1f|%.1f|%.2f|%.2f|%s|%s|'%(
            r['part'],r['method'],r['seed'],r['queries'],r['search_s'],c['cost_s'],r['native_ms'],c['loss'],c['bounded'],r['selected']))
    lines += ['', '状态：%s；错误：%s。'%(value['status'],error),
        '搜索秒包含所有查询、核验和控制，确认单列；相同选择也各自实际确认。无LLM调用，不将此表代替原完整方法回放或质量认证。',
        '原始数据：`%s`。'%out]
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--resume-preflight-failure',action='store_true')
    p.add_argument('--resume-controller-binding',action='store_true')
    a=p.parse_args();root=a.run.resolve();out=root/'live_search'
    frozen=read(root/'search_freeze.json')['files']
    assert all(sha(Path(__file__).parent/name)==digest for name,digest in frozen.items())
    assert not (a.resume_preflight_failure and a.resume_controller_binding)
    if a.resume_controller_binding:
        previous=read(out/'result.json')
        assert previous['error']=='''TypeError("dict() got multiple values for keyword argument 'key'")'''
        active=read(out/'active.json');end=read(out/'complete.json')
        assert (active['part'],active['method'],active['seed'])==('safeauto','joint',0)
        partial=out/'safeauto_joint_0';assert len(read(partial/'trace.json'))==1
        save(partial/'resume_search.json',dict(previous_active_s=end['epoch']-active['epoch']))
        results=previous['searches'];order=read(out/'frozen.json')['order']
        deadline=read(out/'resume.json')['deadline'];assert time.time()+180<deadline
        archive=out/'controller_binding_failure';archive.mkdir()
        for name in ('result.json','complete.json','active.json'):(out/name).rename(archive/name)
        source=snapshot(out/'controller_resume_source')
        save(out/'controller_resume.json',dict(epoch=time.time(),deadline=deadline,
            source_manifest=read(source/'source_manifest.json'),
            reason='Remove duplicate query metadata; replay saved reference without another GPU call.'))
    elif a.resume_preflight_failure:
        previous=read(out/'result.json');assert previous['status']=='incomplete'
        failed=out/'impromptu_fixed_0'
        assert 'unrecognized arguments: --fresh-input-blocks' in (failed/'query_00_supervisor/query_00.log').read_text()
        assert not (failed/'query_00/records.json').exists()
        spent=read(out/'complete.json')['epoch']-(read(out/'active.json')['deadline']-10800)
        assert 0<spent<10800
        results=previous['searches'];order=read(out/'frozen.json')['order']
        archive=out/'preflight_failure';archive.mkdir()
        failed.rename(archive/failed.name)
        for name in ('result.json','complete.json','active.json','waiting.json'):
            (out/name).rename(archive/name)
        source=snapshot(out/'resume_source')
        deadline=time.time()+10800-spent
        save(out/'resume.json',dict(epoch=time.time(),previous_active_s=spent,deadline=deadline,
            reason='User continued on 11/05; repair pre-model CLI mismatch, preserve completed search and original active-time cap.',
            source_manifest=read(source/'source_manifest.json')))
    else:
        out.mkdir();source=snapshot(out/'source')
        order=[(part,method,seed) for seed in (0,1)
               for method in (('fixed','forward','joint') if seed==0 else ('joint','forward','fixed'))
               for part in ('safeauto','impromptu','minddrive')]
        save(out/'frozen.json',dict(epoch=time.time(),order=order,search_sha256=frozen,
             source_manifest=read(source/'source_manifest.json')))
        campaign_deadline=read(root/'safeauto_supervisor/progress.json')[0]['started_epoch']+18*3600
        while not (root/'minddrive_closed_loop/complete.json').exists():
            assert time.time()<campaign_deadline
            save(out/'waiting.json',dict(epoch=time.time(),phase='waiting_for_driving_queue'));time.sleep(5)
        deadline=min(campaign_deadline,time.time()+10800);results=[]
    error=None
    try:
        for part,method,seed in order:
            if any((r['part'],r['method'],r['seed'])==(part,method,seed) for r in results):continue
            assert time.time()+180<deadline and shutil.disk_usage(ROOT).free>=25*2**30
            save(out/'active.json',dict(part=part,method=method,seed=seed,epoch=time.time(),deadline=deadline))
            results.append(execute_search(root,out,part,method,seed,deadline))
            report(out,results,None)
    except Exception as exc: error=repr(exc)
    report(out,results,error)
    save(out/'complete.json',dict(status='complete' if len(results)==18 else 'incomplete',epoch=time.time(),error=error))


if __name__=='__main__':main()
