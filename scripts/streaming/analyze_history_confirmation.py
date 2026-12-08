"""Two registered service starts; fidelity uses a common full-history reference."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from flashdrive_candidate_probe import launch_config
from flashdrive_phase_stream import coverage
from history_confirmation_metrics import compare_numeric


RULES=('every2','ingest_first','latest','ordinary')
LABELS=('Every 2 inputs','Ingestion first','Latest ready','Every input')


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(checks):
    values=list(checks)
    assert values
    return dict(n=len(values),mean_xy_m=statistics.mean(c['mean_xy_m'] for c in values),
        max_xy_m=max(c['max_xy_m'] for c in values),
        rotation_max_component=max(c['rotation_max_component'] for c in values),
        text_differences=sum(not c['text_equal'] for c in values),
        outside_tolerance=sum(not c['pass'] for c in values))


def analyze(root):
    frozen=read(root/'frozen.json');finished=read(root/'supervisor/finished.json')
    assert len(finished['records'])==2
    for name,digest in frozen['sources'].items():assert sha(root/'source'/name)==digest,name
    assert sha(Path('findings/streaming/history_confirmation_protocol_20261107.md'))==frozen['protocol_sha256']
    records=[];builds=[];references=[]
    for start in range(2):
        base=root/('start'+str(start));complete=read(base/'complete.json')
        assert complete['raw_sha256']==frozen['raw_sha256']
        assert complete['worker_sha256']==frozen['sources']['history_confirmation_worker.py']
        builds.append(read(base/'cache_after_warmup.json'))
        full=read(base/'full_references.json');ref=full['references'][0];references.append(ref)
        checks={i:compare_numeric(full['references'][1][i],r) for i,r in ref.items()}
        assert checks==full['self_checks']
        flows={r:read(base/(r+'.json')) for r in RULES}
        common=sorted(set.intersection(*({o['index'] for o in f['outputs']} for f in flows.values())))
        rows=[]
        for rule,f in flows.items():
            s=f['summary'];outputs={str(o['index']):o for o in f['outputs']}
            own={i:compare_numeric(o,f['reference'][i]) for i,o in outputs.items()}
            full_checks={i:compare_numeric(o,ref[i]) for i,o in outputs.items()}
            assert own==f['replay_checks'] and full_checks==f['full_checks']
            exact=sum(all(o[k]==f['reference'][i][k] for k in ('xyz','rot','cot')) for i,o in outputs.items())
            assert len(outputs)-exact==len(s['differing_indices'])
            assert s['numeric_pass']==(s['history_exact'] and all(c['pass'] for c in own.values()))
            for b in (400,500,1000):
                assert coverage(f['rows'],200000000,89,b*1000000)==s['budgets'][str(b)]['all']
            generated=[r for r in f['rows'] if r['generated']]
            rows.append(dict(rule=rule,summary=s,own=aggregate(own.values()),own_exact=exact,
                full_all=aggregate(full_checks.values()),
                full_common=aggregate(full_checks[str(i)] for i in common),
                full_common_minADE_m=statistics.mean(outputs[str(i)]['minADE_m'] for i in common),
                publish_age_median_ms=statistics.median((r['publish_ns']-r['source_ns'])/1e6 for r in generated),
                publish_interval_median_ms=statistics.median((b['publish_ns']-a['publish_ns'])/1e6 for a,b in zip(generated,generated[1:]))))
        records.append(dict(start=start,common_indices=common,self_repeat=aggregate(checks.values()),
            self_exact=sum(all(full['references'][1][i][k]==r[k] for k in ('xyz','rot','cot')) for i,r in ref.items()),
            complete=complete,flows=rows))
    assert builds[0].keys()==builds[1].keys()
    changed=[k for k in builds[0] if launch_config(builds[0][k])!=launch_config(builds[1][k])]
    cross=aggregate(compare_numeric(references[1][i],r) for i,r in references[0].items())
    return dict(root=str(root),frozen_sha256=sha(root/'frozen.json'),analysis_sha256=sha(Path(__file__)),starts=records,
        supervisor=finished,
        cross_start_full_reference=cross,cross_start_changed_launches=changed,
        process_wall_s=sum(r['wall_s'] for r in finished['records']),
        source_files={str(p.relative_to(root)):sha(p) for p in root.glob('start*/*.json')})


def write_report(report,out):
    flows=[f for s in report['starts'] for f in s['flows']]
    gains={400:[],500:[]}
    for s in report['starts']:
        by_rule={f['rule']:f for f in s['flows']}
        for b,rule in ((400,'every2'),(500,'ingest_first')):
            gains[b].append(100*(by_rule[rule]['summary']['budgets'][str(b)]['all']-by_rule['latest']['summary']['budgets'][str(b)]['all']))
    lines=['# 两次独立启动：历史保留的服务确认','',
        f"两启动四规则共8条流均有完整记录，{sum(f['summary']['numeric_pass'] for f in flows)}/8通过登记执行门。每两帧生成、摄取优先和latest-ready的六条流均通过；普通每帧完整处理第二启动的自身回放/最终历史检查失败。",
        f"同启动配对，相对latest-ready：400ms预算下每两帧生成高{min(gains[400]):.2f}–{max(gains[400]):.2f}个百分点；500ms下摄取优先高{min(gains[500]):.2f}–{max(gains[500]):.2f}个百分点。保留历史的两种规则均在两启动通过工程执行门；every2的90份输出也与全历史数值参照逐值一致。",'',
        '5Hz、89输入、17.8秒，同一修复FlashDrive产物。每次独立启动轮换规则顺序。原精确门首轮单列，不混入本次重复。',
        '执行门：文字一致、每份输出最大XY点距≤5cm、最终有效历史一致。此为登记的开发工程容差；旋转差异另报。',
        '保真参照为同一启动、同一后端、完整历史且每输入生成的离线运行。各规则按自己的接纳历史核验执行，另与完整历史核验保真。','',
        '|启动|规则|发布/接纳|400ms覆盖|500ms覆盖|自身回放精确/总数|执行超容差|历史一致|执行门|共同目标数|共同目标平均偏离(m)|共同目标最大点距(m)|共同目标文字差异|',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for start in report['starts']:
        for f in start['flows']:
            s=f['summary'];c=f['full_common']
            lines.append(f"|{start['start']}|{f['rule']}|{s['outputs']}/{s['accepted']}|{100*s['budgets']['400']['all']:.2f}%|{100*s['budgets']['500']['all']:.2f}%|{f['own_exact']}/{s['outputs']}|{f['own']['outside_tolerance']}|{s['history_exact']}|{s['numeric_pass']}|{c['n']}|{c['mean_xy_m']:.6f}|{c['max_xy_m']:.6f}|{c['text_differences']}|")
    lines.extend(['','![相同目标上的保真与新鲜度](history_confirmation_20261107.png)','',
        '每个点代表一次启动。横轴是整个观察期内的超预算时间比例（含无结果启动期），纵轴是同启动四规则共同发布目标上的平均XY轨迹距离；两轴越小越好。X标记为执行门失败，仅保留观测，不授予交付资格。保真统计含排空阶段输出，新鲜度只积分17.8秒观察期；共同目标保真与全流覆盖使用不同分母。','',
        '|启动|全历史自重复精确/总数|平均XY(m)|最大XY(m)|文字差异|超容差|',
        '|---|---|---|---|---|---|'])
    for s in report['starts']:
        c=s['self_repeat'];lines.append(f"|{s['start']}|{s['self_exact']}/{c['n']}|{c['mean_xy_m']:.6f}|{c['max_xy_m']:.6f}|{c['text_differences']}|{c['outside_tolerance']}|")
    lines.extend(['','以下为各规则全部发布目标相对完整历史的统计，目标集合不同，不替代上面的共同目标配对。','',
        '|启动|规则|目标数|平均XY(m)|最大XY(m)|文字差异|','|---|---|---|---|---|---|'])
    for s in report['starts']:
        for f in s['flows']:
            c=f['full_all'];lines.append(f"|{s['start']}|{f['rule']}|{c['n']}|{c['mean_xy_m']:.6f}|{c['max_xy_m']:.6f}|{c['text_differences']}|")
    c=report['cross_start_full_reference']
    lines.extend(['',f"跨启动完整历史参照：平均XY {c['mean_xy_m']:.6f}m、最大XY {c['max_xy_m']:.6f}m、文字差异{c['text_differences']}/{c['n']}。"])
    lines.extend(['',f"两进程实际费用（加载、准备、预热、参照、服务及核验）：{report['process_wall_s']:.2f}秒。跨启动调优选择变化：{len(report['cross_start_changed_launches'])}。",'',
        '完整逐输出统计、全部发布目标及共同目标的保真、任务误差、旋转差异、发布年龄/间隔、自重复和来源SHA见同名JSON。稀疏固定历史消融的0.98m不用于本服务图；不同片段、种子和启动不混作独立质量认证样本。','',
        '重建：`python scripts/streaming/analyze_history_confirmation.py --run runs/streaming/history_confirmation_20261107 --out findings/streaming/history_confirmation_20261107`。'])
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')


def plot(report,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.2),sharey=True)
    for ax,b in zip(axes,(400,500)):
        for j,(rule,label) in enumerate(zip(RULES,LABELS)):
            points=[]
            for s in report['starts']:
                f=next(f for f in s['flows'] if f['rule']==rule)
                points.append((100*(1-f['summary']['budgets'][str(b)]['all']),f['full_common']['mean_xy_m'],f['summary']['numeric_pass']))
            ax.plot([p[0] for p in points],[p[1] for p in points],color=f'C{j}',alpha=.6,linewidth=1)
            for i,(x,y,passed) in enumerate(points):
                ax.scatter(x,y,color=f'C{j}',marker=('o','^')[i] if passed else 'X',label=label if i==0 else None,s=35)
        ax.set_title(f'{b}ms age budget');ax.set_xlabel('Time over budget (%)');ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean trajectory deviation (m)')
    axes[0].legend(fontsize=8);fig.tight_layout()
    for ext in ('pdf','png'):fig.savefig(out.with_suffix('.'+ext),dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report=analyze(a.run)
    a.out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    write_report(report,a.out);plot(report,a.out)
    print(json.dumps(dict(starts=len(report['starts']),wall_s=report['process_wall_s'])))
