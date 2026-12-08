"""Summarize actual P2 queries and independent confirmations without choosing anew."""
import argparse
import json
from pathlib import Path
from statistics import mean
from run_structure_cpu import ROOT,save,sha
from structure_p2_live import RUN,FIND


def main():
    global RUN,FIND
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,default=RUN);parser.add_argument('--find',type=Path,default=FIND)
    args=parser.parse_args();RUN=args.run;FIND=args.find
    payload=json.loads((FIND/'results.json').read_text())
    searches=payload['searches'];lines=['# P2：新周期上的真实在线搜索','',
        'Alpamayo，300ms周期、400ms年龄预算。源画像来自5Hz；四种方法均获得源目录及源最佳，迁移方法进一步使用阶段模型。每次查询实际启动GPU进程，选择后另起进程确认。','',
        '|启动|方法|源最佳→目标选择|查询数|查询秒|首次查询覆盖率%|确认覆盖率%|确认执行门|',
        '|---|---|---|---:|---:|---:|---:|---|']
    checks=0;query_records=[];repeatability=[]
    for s in searches:
        c=s['confirmation'];first=s['trace'][0];text='无合格选择' if c is None else ('通过' if c['qualified'] else '失败')
        cov='—' if c is None else f"{100-c['loss']:.2f}"
        lines.append(f"|{s['seed']}|{s['method']}|{s['source_best']} → {s['selected']}|{len(s['trace'])}|{s['query_s']:.1f}|{100-first['loss']:.2f}|{cov}|{text}|")
        for r in s['trace']+([c] if c else []):
            assert sha(Path(r['observation']))==r['observation_sha256'];checks+=1
            data=json.loads(Path(r['observation']).read_text());summary=data['summary']
            assert abs(r['loss']-100*(1-summary['budgets']['400']['after_1s']))<1e-9
            assert summary['offered']==29 and summary['accepted']==29
            refs=json.loads((Path(r['observation']).parent/'full_references.json').read_text())['self_checks']
            repeatability.append(dict(method=s['method'],seed=s['seed'],path=r['observation'],
                protocol=r.get('protocol','v1'),failed_targets=sum(not v['pass'] for v in refs.values()),
                targets=len(refs),max_xy_m=max(v['max_xy_m'] for v in refs.values()),candidate_qualified=r['qualified']))
            query_records.append(dict(method=s['method'],seed=s['seed'],path=r['observation'],cost_s=r['cost_s'],qualified=r['qualified'],loss=r['loss']))
    lines+=['',f"状态：{payload['status']}。已完成{len(searches)}/12次搜索；错误：{payload['error']}。",'',
        '每次搜索的源画像成本另计5条历史流；各方法相同。查询秒包含缓存复制、加载、预热、参照回放、真实流和执行核验；独立确认费用另存在结果JSON中。',
        '执行门沿用文字相同、最大轨迹点XY偏离≤5cm、最终有效历史一致与缓存身份不变。全部输入按新周期推进，与新周期的全生成参照比较。',
        '本表是实际确认覆盖率；未把开发查询最优称为隐藏真值。source模型初始预测、每次实测更新及失败查询全部保留。']
    if RUN.name.endswith('_v2'):
        lines+=['','## 参照自身重复性（与候选执行门分列）','',
            'seed0的reuse、joint沿用v1完整结果，其余为v2。v2保留候选5cm、文字、历史与身份门；参照自身数值超限单独报告。旧中止的三笔贪心尝试完整保留在v1目录，并计入总活动费用。',
            f"当前完整搜索中{sum(r['failed_targets']>0 for r in repeatability)}/{len(repeatability)}个进程存在参照自身超限。逐目标详情见reference_repeatability.json。"]
        save(FIND/'reference_repeatability.json',repeatability)
    if payload.get('error') and 'reference self-replay failed' in payload['error']:
        active=json.loads((RUN/'active.json').read_text());folder=Path(active['query'])
        refs=json.loads((folder/'full_references.json').read_text())
        failures={k:v for k,v in refs['self_checks'].items() if not v['pass']}
        save(FIND/'stop_diagnostic.json',dict(query=str(folder),failed_reference_checks=failures,
            total_reference_checks=len(refs['self_checks']),
            metadata=json.loads((folder/'complete.json').read_text()),
            completed_gpu_attempts=len(list(RUN.glob('*/*_supervisor/finished.json')))))
        lines+=['','## 停止原因','',
            f"可回访贪心第3笔查询的参照自身回放，在{len(refs['self_checks'])}个目标中有{len(failures)}个超出预登记5cm门。队列自动停止，保留2组完整搜索和第三组部分结果。"]
        for index,c in failures.items():
            lines.append(f"- 原始窗口{index}：文字一致={c['text_equal']}，平均XY偏离{100*c['mean_xy_m']:.2f}cm，最大轨迹点偏离{100*c['max_xy_m']:.2f}cm。")
        lines.append('该进程的在线流与其同历史回放本身通过核验；触发停止的是两次全生成参照之间的差异。未修改门槛或重试该样本。')
    (FIND/'report.md').write_text('\n'.join(lines)+'\n')
    save(FIND/'report_audit.json',dict(completed_searches=len(searches),observation_hash_checks=checks,records=query_records))
    print(json.dumps(dict(status=payload['status'],searches=len(searches),checks=checks)))
if __name__=='__main__':main()
