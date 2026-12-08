"""Post-run P2 cost and repeatability audit; never feeds outcomes to search."""
import argparse
import json
from pathlib import Path
from statistics import median
from interaction_search import conservative
from run_structure_cpu import ROOT,save,sha
from structure_service_model import coverage


def audit_observation(r):
    path=Path(r['observation']);assert sha(path)==r['observation_sha256']
    data=json.loads(path.read_text());meta=json.loads((path.parent/'complete.json').read_text())
    assert r['qualified']==bool(meta['completed'] and meta['numeric_pass'])
    assert meta['completed'] and meta['threads']==meta['interop_threads']==24
    assert not meta['changed_launches'] and not meta['added_launches']
    summary=data['summary'];assert len(data['rows'])==summary['accepted']==summary['offered']==29
    publications=[(x['source_ns']/1e6,x['publish_ns']/1e6) for x in data['rows'] if x['generated']]
    for budget in (400,500,1000):
        for label,trim in [('all',0),('after_1s',1000)]:
            assert abs(coverage(publications,8700,budget,trim)-summary['budgets'][str(budget)][label])<1e-9
    assert abs(r['loss']-100*(1-summary['budgets']['400']['after_1s']))<1e-9


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--find',type=Path,default=ROOT/'findings/streaming/structure_p2_20261111_v2')
    args=parser.parse_args();out=args.find
    payload=json.loads((out/'results.json').read_text());searches=payload['searches']
    best={}
    for s in searches:
        for r in s['trace']:
            if r['qualified']:best[s['seed']]=min(best.get(s['seed'],100.),r['loss'])
    records=[]
    for s in searches:
        seen={};elapsed=0.;curve=[];first_hit=None;first_dense=None
        for i,r in enumerate(s['trace'],1):
            audit_observation(r)
            elapsed+=r['cost_s'];seen.setdefault(r['key'],[]).append(r)
            if first_dense is None and r['qualified'] and r['summary']['outputs']==29:
                first_dense=dict(query=i,cost_s=elapsed,key=r['key'])
            eligible=[k for k,rs in seen.items() if all(x['qualified'] for x in rs)]
            selected=min(eligible,key=lambda k:conservative(seen[k])) if eligible else None
            loss=conservative(seen[selected]) if selected else None
            point=dict(query=i,cost_s=elapsed,selected=selected,conservative_loss=loss)
            curve.append(point)
            if first_hit is None and loss is not None and loss<=best[s['seed']]+2:
                first_hit=point
        assert selected==s['selected']
        assert abs(elapsed-s['query_s'])<1e-6
        c=s['confirmation']
        if c:audit_observation(c)
        records.append(dict(method=s['method'],seed=s['seed'],curve=curve,first_hit=first_hit,first_qualified_dense=first_dense,
            first_key=s['trace'][0]['key'],first_coverage=100-s['trace'][0]['loss'],
            first_qualified=s['trace'][0]['qualified'],selected=selected,query_s=s['query_s'],
            confirmation_coverage=None if c is None else 100-c['loss'],
            confirmation_qualified=False if c is None else c['qualified'],
            confirmation_outputs=0 if c is None else c['summary']['outputs'],
            confirmation_cost_s=0 if c is None else c['cost_s']))
    lines=['# P2查询费用与交付分析','',
        '首次达标采用同seed、所有方法已观测的合格查询中最好覆盖率减2个百分点作描述性参照；逐步重建控制器的保守选择，独立确认单列。该参照在搜索结束后计算，未用于提案或选择。', '',
        '|方法|完成搜索|首次达标次数|首次达标中位查询/秒（成功项）|首查覆盖率中位%（含失败）|首查通过|确认通过|确认覆盖率中位%（通过项）|',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for method in ('reuse','joint','coordinate_forward','smac'):
        rs=[r for r in records if r['method']==method]
        if not rs:continue
        hits=[r['first_hit'] for r in rs if r['first_hit']]
        valid=[r['confirmation_coverage'] for r in rs if r['confirmation_qualified']]
        hit='未达' if not hits else f"{median(r['query'] for r in hits):g} / {median(r['cost_s'] for r in hits):.1f}"
        cov='—' if not valid else f'{median(valid):.2f}'
        lines.append(f"|{method}|{len(rs)}|{len(hits)}/{len(rs)}|{hit}|{median(r['first_coverage'] for r in rs):.2f}|{sum(r['first_qualified'] for r in rs)}/{len(rs)}|{len(valid)}/{len(rs)}|{cov}|")
    lines+=['','图中叉号为未通过候选门的测量，性能仍记录但不参与合格选择；圆点为通过。首查覆盖率需与首查通过次数同时阅读。','', '## 每次实际交付','',
        '|seed|方法|首查|选择|确认覆盖率%|确认门|确认输出数/29|查询秒|确认秒|',
        '|---:|---|---|---|---:|---|---:|---:|---:|']
    for r in records:
        cov='—' if r['confirmation_coverage'] is None else f"{r['confirmation_coverage']:.2f}"
        lines.append(f"|{r['seed']}|{r['method']}|{r['first_key']}|{r['selected']}|{cov}|{r['confirmation_qualified']}|{r['confirmation_outputs']}/29|{r['query_s']:.1f}|{r['confirmation_cost_s']:.1f}|")
    lines+=['','## 实际生成节奏（解释性分析）','',
        '从账本识别首次通过候选门且发布29/29份结果的查询。此项解释换周期后的安排变化，不替代预登记的2个百分点达标指标。', '',
        '|方法|各轮首次合格29/29查询数|对应费用s|','|---|---|---|']
    for method in ('reuse','joint','coordinate_forward','smac'):
        rs=sorted((r for r in records if r['method']==method),key=lambda r:r['seed'])
        steps=[r['first_qualified_dense']['query'] if r['first_qualified_dense'] else None for r in rs]
        costs=[round(r['first_qualified_dense']['cost_s'],1) if r['first_qualified_dense'] else None for r in rs]
        lines.append(f'|{method}|{steps}|{costs}|')
    run=ROOT/'runs/streaming'/out.name
    frozen=json.loads((run/'freeze.json').read_text());old=Path(frozen['prior_run'])
    assert sha(old/'complete.json')==frozen['prior_complete_sha256']
    attempts=[]
    for root in (old,run):
        for p in sorted(root.glob('*/*_supervisor/finished.json')):
            row=json.loads(p.read_text())['records'][0]
            attempts.append(dict(path=str(p),**row))
    save(out/'analysis.json',dict(results_sha256=sha(out/'results.json'),analysis_source_sha256=sha(Path(__file__)),observed_best_loss=best,
        searches=records,gpu_attempts=attempts,process_s=sum(r['wall_s'] for r in attempts)))
    lines+=['','## 活动费用','',f"含v1中止尝试共{len(attempts)}个正式GPU进程，合计{sum(r['wall_s'] for r in attempts):.1f}秒。查询费用另外包含复制缓存等控制器开销，原接线试跑185.35秒另计；源5条历史流成本不在新增目标查询中。",'',
        f"状态：{payload['status']}。确认失败保留为失败，不用开发最佳值替换。成功项中位数必须连同达标次数阅读；未达项未伪造达标时间。"]
    (out/'analysis.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=['reuse','joint','coordinate_forward','smac']
    labels=['Profile transfer','Joint','Revisiting greedy','SMAC']
    colors=['#0072b2','#e69f00','#009e73','#cc79a7']
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for i,(method,label,color) in enumerate(zip(methods,labels,colors)):
        rs=[r for r in records if r['method']==method]
        for r in rs:
            offset=(r['seed']-1)*.13
            axes[0].scatter(i+offset,r['first_coverage'],color=color,
                marker='o' if r['first_qualified'] else 'x')
            if r['confirmation_coverage'] is not None:
                axes[2].scatter(i+offset,r['confirmation_coverage'],color=color,
                    marker='o' if r['confirmation_qualified'] else 'x')
            curve=[p for p in r['curve'] if p['conservative_loss'] is not None]
            axes[1].plot([p['cost_s'] for p in curve],[100-p['conservative_loss'] for p in curve],
                color=color,alpha=.4,marker='.',label=label if r==rs[0] else None)
    for ax in (axes[0],axes[2]):
        ax.set_xticks(range(4),['Transfer','Joint','Greedy','SMAC'],rotation=20)
    for ax in axes:
        ax.set_ylabel('Time within 400 ms budget (%)');ax.set_ylim(bottom=0);ax.grid(alpha=.2)
    axes[0].set_title('First target query')
    axes[1].set_title('Qualified incumbent during search');axes[1].set_xlabel('Paid target-query time (s)')
    axes[1].legend(fontsize=7)
    axes[2].set_title('Independent confirmation')
    fig.tight_layout();fig.savefig(out/'search_and_confirmation.pdf');fig.savefig(out/'search_and_confirmation.png',dpi=160)
    plt.close(fig)
    print(json.dumps(dict(searches=len(records),attempts=len(attempts))))

if __name__=='__main__':main()
