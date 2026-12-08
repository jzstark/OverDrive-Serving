"""Replay the first qualified dense-output event without changing frozen P2 data."""
import json
from pathlib import Path
from statistics import median
from analyze_structure_p2 import audit_observation
from run_structure_cpu import ROOT,save,sha

METHODS=['reuse','smac','coordinate_forward','joint']
LABELS=['Profile transfer','SMAC','Revisiting greedy','Joint']


def first_event(trace, target_count):
    elapsed=0.
    for i,r in enumerate(trace,1):
        assert r['cost_s']>=0
        elapsed+=r['cost_s']
        if r['qualified'] and r['summary']['outputs']==target_count:
            return dict(query=i,cost_s=elapsed,key=r['key'])
    return None


def main():
    source=ROOT/'findings/streaming/structure_p2_20261111_v2/results.json'
    out=ROOT/'findings/streaming/p2_first_delivery_20261111';out.mkdir(exist_ok=True)
    records=[];hashes={str(source.relative_to(ROOT)):sha(source)}
    for search in json.loads(source.read_text())['searches']:
        for r in search['trace']:
            audit_observation(r)
            data=json.loads(Path(r['observation']).read_text())
            published=[x['index'] for x in data['outputs']]
            generated=[x['index'] for x in data['rows'] if x['generated']]
            assert published==generated and len(set(published))==len(published)
            assert len(published)==r['summary']['outputs']
            hashes[r['observation']]=sha(Path(r['observation']))
        event=first_event(search['trace'],29)
        records.append(dict(method=search['method'],seed=search['seed'],first=event,
            full_query_s=search['query_s'],confirmation_key=search['selected'],
            same_key_as_final_confirmation=event is not None and event['key']==search['selected']))
    rows=[]
    for method in METHODS:
        rs=sorted((r for r in records if r['method']==method),key=lambda x:x['seed'])
        hits=[r['first'] for r in rs if r['first']]
        rows.append(dict(method=method,runs=len(rs),successes=len(hits),
            queries=[r['first']['query'] if r['first'] else None for r in rs],
            costs=[r['first']['cost_s'] if r['first'] else None for r in rs],
            median_cost_s=median(r['cost_s'] for r in hits) if len(hits)>len(rs)/2 else None))
    lines=['# 周期改变后，画像迁移以中位一次测量恢复合格的逐帧输出','',
        '从冻结P2的60笔查询及实际发布账本重算：事件为通过既有执行门且发布29/29份结果。每个事件仅依赖已经完成的查询；累计费用包括此前失败查询。此为补充的首次达成分析，原2pp指标及完整搜索结果保留。','',
        '|方法|三轮首次事件查询序号|累计费用s|中位费用s|相对迁移的费用降幅|','|---|---|---|---:|---:|']
    for r in rows:
        reduction='—' if r['method']=='reuse' else f"{100*(1-rows[0]['median_cost_s']/r['median_cost_s']):.1f}%"
        lines.append(f"|{r['method']}|{r['queries']}|{[round(x,1) for x in r['costs']]}|{r['median_cost_s']:.1f}|{reduction}|")
    lines+=['','## 成本与交付的分工','',
        '这里的秒数是首次事件前的实际累计查询费用。原实验各方法都继续到五次查询；离线截断不等于已经执行了提前停止和独立交付。最终12次确认全通过，验证完整搜索所选候选；首次事件候选身份及其是否与最终选择相同逐次列入results.json。',
        '源画像每轮五条流属于旧条件下已付的构建成本；目标新增费用不重复计费。各方法共享源目录和源最佳。源五条流文件分别绑定哈希，原历史流没有逐流完整构建墙钟，不能用其流内时长代替源画像获取成本；端到端冷启动总成本因此不从本表推算。',
        '29/29表示输出节奏，年龄覆盖率仍由独立账本指标衡量。原2pp性能评价见../structure_p2_20261111_v2/analysis.md。']
    for seed in range(3):
        for rule in ['ordinary','fixed','every4','planned','ingest_first']:
            p=ROOT/f'runs/streaming/continuous_service_20261105/paired/stream{seed}/2_{rule}.json'
            hashes[str(p.relative_to(ROOT))]=sha(p)
    save(out/'results.json',dict(records=records,summary=rows,sources=hashes,script_sha256=sha(Path(__file__))))
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for row,label in zip(rows,LABELS):
        for ax,field,end in zip(axes,['query','cost_s'],[5,500]):
            hits=sorted(r['first'][field] for r in records if r['method']==row['method'] and r['first'])
            ax.step([0]+hits+[end],[0]+[(i+1)/row['runs'] for i in range(len(hits))]+[len(hits)/row['runs']],where='post',label=label)
            ax.set_ylim(0,1.05);ax.grid(alpha=.2);ax.set_ylabel('Fraction reaching qualified 29/29 output')
    axes[0].set_xlabel('Target queries');axes[1].set_xlabel('Cumulative target measurement cost (s)')
    axes[0].legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'first_delivery.pdf');fig.savefig(out/'first_delivery.png',dpi=160)
    print(json.dumps(rows))

if __name__=='__main__':main()
