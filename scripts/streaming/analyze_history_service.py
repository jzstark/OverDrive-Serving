"""Report same-artifact service and matched-target quality separately."""
import json
from pathlib import Path
from statistics import mean,median

from flashdrive_candidate_probe import sha,save
from flashdrive_phase_stream import coverage
from flashdrive_quality_metrics import ade_xy


def main():
    root=Path('runs/streaming/history_retention_20261107');records=[];pairs=[];sources={}
    frozen=json.loads((root/'frozen_service.json').read_text())
    for name,h in frozen['sources'].items():assert sha(root/'service_source'/name)==h
    costs=json.loads((root/'service_supervisor/finished.json').read_text())
    starts=[i for i in range(3) if (root/f'service{i}/complete.json').exists()]
    assert starts
    for start in starts:
        run=root/f'service{start}'
        complete=json.loads((run/'complete.json').read_text())
        assert not complete['changed_launches'] and not complete['added_launches']
        data={}
        for rule in ('every2','ingest_first','latest','ordinary'):
            p=run/(rule+'.json');d=json.loads(p.read_text());data[rule]=d;sources[str(p)]=sha(p)
            s=d['summary']
            assert len(d['rows'])==s['accepted'] and len(d['outputs'])==s['outputs']
            assert s['accepted']+len(s['dropped'])==s['offered']
            for b in (400,500,1000):
                assert abs(coverage(d['rows'],200000000,s['offered'],b*1000000,1000000000)-s['budgets'][str(b)]['after_1s'])<1e-12
            generated=[r for r in d['rows'] if r['generated']]
            ages=[(r['publish_ns']-r['source_ns'])/1e6 for r in generated]
            intervals=[(b['publish_ns']-a['publish_ns'])/1e6 for a,b in zip(generated,generated[1:])]
            accepted_intervals=[(b['source_ns']-a['source_ns'])/1e6 for a,b in zip(d['rows'],d['rows'][1:])]
            records.append(dict(start=start,**s,publish_age_median_ms=median(ages),
                publish_interval_median_ms=median(intervals),publish_interval_mean_ms=mean(intervals),
                accepted_interval_counts={str(v):accepted_intervals.count(v) for v in sorted(set(accepted_intervals))}))
        for rule in ('every2','ingest_first','ordinary'):
            left={r['index']:r for r in data[rule]['outputs']};right={r['index']:r for r in data['latest']['outputs']}
            common=sorted(left.keys()&right.keys());assert common
            for i in common:
                x,y=left[i],right[i];assert x['truth']==y['truth']
                pairs.append(dict(start=start,reference_rule=rule,index=i,
                    delta_minADE_m=y['minADE_m']-x['minADE_m'],
                    distance_m=ade_xy(y['trajectory'][0][0][0],x['trajectory'][0][0][0])))
    dest=Path('findings/streaming/history_service_20261107')
    save(dest.with_suffix('.json'),dict(records=records,paired_targets=pairs,sources=sources,
        costs=costs['records'],starts=starts,registered_starts=3,completed_protocol=costs['all_ok'],
        frozen_sha256=sha(root/'frozen_service.json'),analyzer_sha256=sha(__file__)))
    lines=['# 同一FlashDrive产物：保留历史与latest-ready服务','',
        f"登记三启动，实际完成{len(starts)}次四规则测量；协议全部通过：{costs['all_ok']}。若回放不一致，保留测量并停止依赖重复，不能把表中时间结果称为通过执行核验的交付。",
        '', '5Hz、89输入、17.8秒。5Hz offered序列取原10Hz窗口的偶数index，本文全历史指保留这条共同5Hz序列；与E1的10Hz/5Hz历史消融分开。输入准备在线，视频解码排除。latest按最新已准备输入执行，非按需准备latest-arrival。',
        '', '|启动|规则|接纳/输入|生成|400ms去首秒%|500ms去首秒%|1000ms去首秒%|排空ms|末次摄取年龄ms|各自产出minADE m|',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"|{r['start']}|{r['rule']}|{r['accepted']}/{r['offered']}|{r['outputs']}|"+
            '|'.join(f"{100*r['budgets'][str(b)]['after_1s']:.2f}" for b in (400,500,1000))+
            f"|{r['drain_ms']:.1f}|{r['final_start_age_ms']:.1f}|{r['mean_minADE_m']:.4f}|")
    lines+=['','|启动|规则|发布年龄中位ms|发布间隔中位ms|发布间隔均值ms|','|---:|---|---:|---:|---:|']
    for r in records:
        lines.append(f"|{r['start']}|{r['rule']}|{r['publish_age_median_ms']:.2f}|{r['publish_interval_median_ms']:.2f}|{r['publish_interval_mean_ms']:.2f}|")
    lines+=['','不同规则输出目标不同，上表minADE各自描述，不能直接相减归因。以下仅在同启动共同目标配对；正delta表示latest的误差更大。','',
        '|启动|全历史参照|共同目标数|latest minADE差 m|轨迹距离 m|','|---:|---|---:|---:|---:|']
    for start in starts:
        for rule in ('every2','ingest_first','ordinary'):
            g=[p for p in pairs if p['start']==start and p['reference_rule']==rule]
            lines.append(f"|{start}|{rule}|{len(g)}|{mean(p['delta_minADE_m'] for p in g):+.4f}|{mean(p['distance_m'] for p in g):.4f}|")
    lines+=['','|启动|规则|不逐值一致的发布index|最终历史一致|','|---:|---|---|---|']
    for r in records:lines.append(f"|{r['start']}|{r['rule']}|{r['differing_indices']}|{r['history_exact']}|")
    lines+=['',f"总GPU进程墙钟（包括准备、预热与离线参照）：{sum(r['wall_s'] for r in costs['records']):.2f}s。",'',
        '核验参照为自己接纳序列的同进程完整生成路径；不将稀疏历史与全历史视为等价。输出质量不代替改变节奏的闭环驾驶效果。仅一个原开发片段；诊断额外同步的计时另存，不混入本表。',
        '', '[运行登记](history_service_protocol_20261107.md)；原事件与数值轨迹保留在runs目录。']
    dest.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(flows=len(records),outputs=sum(r['outputs'] for r in records),common_pairs=len(pairs))))


if __name__=='__main__':main()
