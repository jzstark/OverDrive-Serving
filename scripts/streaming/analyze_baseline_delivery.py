"""Audit completed baseline streams and render same-batch delivery attribution."""
import json
from pathlib import Path
from statistics import mean,median
from run_structure_cpu import ROOT,save,sha
from flashdrive_phase_stream import coverage


def flow_metrics(rows,period_ns,count,budgets,trim_ns=0):
    assert len(rows)==count
    assert [r['source_ns'] for r in rows]==[i*period_ns for i in range(count)]
    for r in rows:
        assert r['model_start_ns']>=r['source_ns']
        assert r['publish_ns']>=r['model_start_ns']
        if 'prepare_start_ns' in r:
            assert r['prepare_start_ns']>=r['source_ns']
            assert r['prepare_end_ns']>=r['prepare_start_ns']
            assert r['model_start_ns']>=r['prepare_end_ns'],f"model precedes preparation end at source {r['source_ns']}"
    assert all(b['publish_ns']>=a['publish_ns'] for a,b in zip(rows,rows[1:]))
    pubs=[r for r in rows if r['generated']]
    return dict(count=count,outputs=len(pubs),drain_ms=rows[-1]['publish_ns']/1e6,
        mean_response_ms=mean((r['publish_ns']-r['source_ns'])/1e6 for r in pubs),
        final_start_lag_ms=(rows[-1]['model_start_ns']-rows[-1]['source_ns'])/1e6,
        coverage={str(b):coverage(rows,period_ns,count,b*1000000,trim_ns) for b in budgets})


def paired_changes(records):
    groups={}
    for r in records:groups.setdefault((r['model'],r['campaign'],r['block']),{})[r['variant']]=r
    pairs=[]
    for (model,campaign,block),group in groups.items():
        steps=([('repaired_serial','repaired_pipe'),('repaired_pipe','every2'),('upstream_serial','every2')]
            if model=='Alpamayo' else [('native_serial','optimized_serial'),
                ('optimized_serial','optimized_pipe'),('native_serial','optimized_pipe')])
        for before,after in steps:
            if before not in group or after not in group:continue
            a,b=group[before],group[after]
            pairs.append(dict(model=model,campaign=campaign,block=block,before=before,after=after,
                qualified=a['qualified'] and b['qualified'],drain_reduction_pct=100*(1-b['drain_ms']/a['drain_ms']),
                response_reduction_pct=100*(1-b['mean_response_ms']/a['mean_response_ms']),
                coverage_gain_pp={k:100*(b['coverage'][k]-a['coverage'][k]) for k in a['coverage'] if k in b['coverage']}))
    return pairs


def main():
    out=ROOT/'findings/streaming/baseline_delivery_20261111';out.mkdir(exist_ok=True)
    b1_path=ROOT/'findings/streaming/baseline_b1_20261111/results.json'
    remaining=[ROOT/f'findings/streaming/{name}/results.json' for name in
        ['baseline_remaining_20261111','baseline_simlingo_retry_20261111',
         'baseline_minddrive_retry_v2_20261111','baseline_impromptu_retry_v2_20261111',
         'baseline_minddrive_clock_20261111']]
    records=[];sources={};repairs=[];invalid_flows=[];impromptu_outputs={}
    if b1_path.exists():
        sources[str(b1_path)]=sha(b1_path);b1=json.loads(b1_path.read_text())
        for r in b1['runs']:
            path=Path(r['observation']);assert sha(path)==r['observation_sha256'];data=json.loads(path.read_text())
            value=flow_metrics(data['rows'],200000000,89,[400,500,1000],1000000000)
            for b,c in value['coverage'].items():assert abs(c-r['summary']['budgets'][b]['after_1s'])<1e-10
            sources[str(path)]=sha(path)
            records.append(dict(model='Alpamayo',campaign='baseline_b1_20261111',block=r['block'],variant=r['variant'],qualified=r['qualified'],**value))
        for block in range(5):
            pair={r['variant']:r for r in b1['runs'] if r['block']==block}
            if not all(v in pair for v in ['upstream_serial','repaired_serial']):continue
            x,y=[json.loads(Path(pair[v]['observation']).read_text()) for v in ['upstream_serial','repaired_serial']]
            from history_confirmation_metrics import compare_numeric
            checks=[compare_numeric(a,b) for a,b in zip(x['outputs'],y['outputs'])]
            repairs.append(dict(block=block,targets=len(checks),text_changes=sum(not c['text_equal'] for c in checks),
                exact_xy=sum(c['max_xy_m']==0 for c in checks),over_5cm=sum(c['max_xy_m']>.05 for c in checks),
                max_xy_m=max(c['max_xy_m'] for c in checks),mean_xy_m=mean(c['mean_xy_m'] for c in checks),
                native_model_ms=pair['upstream_serial']['model_ms'],repaired_model_ms=pair['repaired_serial']['model_ms']))
    for result_path in remaining:
        if not result_path.exists():continue
        sources[str(result_path)]=sha(result_path);rest=json.loads(result_path.read_text())
        for r in rest['runs']:
            if 'path' not in r:continue
            path=Path(r['path']);assert sha(path)==r['result_sha256'];data=json.loads(path.read_text());sources[str(path)]=sha(path)
            if r['model']=='impromptu':impromptu_outputs[result_path.parent.name,r['block'],r['variant']]=data['outputs']
            summary=data if r['model']=='minddrive' else data['summary']
            if r['model']=='minddrive':
                stream=json.loads((path.parent/'stream.json').read_text());rows=stream['rows']
                if 'outputs_file' in stream:assert sha(path.parent/stream['outputs_file'])==stream['outputs_sha256']
            else:rows=data['rows']
            period={'minddrive':100000000,'simlingo':50000000,'impromptu':500000000}[r['model']]
            try:value=flow_metrics(rows,period,summary['count'],[int(b) for b in summary['budgets']])
            except AssertionError as error:
                invalid_flows.append(dict(model=r['model'],campaign=result_path.parent.name,block=r['block'],
                    variant=r['variant'],path=str(path),error=str(error),execution_gate=summary['qualified']))
                continue
            for b,c in value['coverage'].items():assert abs(c-summary['budgets'][b])<1e-10
            records.append(dict(model=r['model']+(' '+r['prompt'] if r['prompt'] else ''),campaign=result_path.parent.name,block=r['block'],
                variant=r['variant'],qualified=summary['qualified'],**value))
    certificate=ROOT/'runs/streaming/interaction_20261103/numeric_certificate/certificate.json'
    cert=json.loads(certificate.read_text());sources[str(certificate)]=sha(certificate)
    reused_requests=[dict(model='SafeAuto',source_date='2026-11-03',native_ms=cert['native_ms'],n=cert['n'],
        **{k:c[k] for k in ['key','options','mean_ms','failures','upper_risk','reproducible']}) for c in cert['candidates']]
    from analyze_decode_tools import trajectory,error
    impromptu_pairs=[];impromptu_pipeline=[]
    for (campaign,block,variant),outputs in impromptu_outputs.items():
        if variant=='native_serial':continue
        baseline=impromptu_outputs.get((campaign,block,'native_serial'))
        if baseline is None:continue
        assert len(baseline)==len(outputs)==33
        distances=[error(trajectory(a['text']),trajectory(b['text'])) for a,b in zip(baseline,outputs)]
        parsed=[d for d in distances if d is not None]
        impromptu_pairs.append(dict(campaign=campaign,block=block,variant=variant,count=len(outputs),
            parsed_pairs=len(parsed),token_exact=sum(a['tokens']==b['tokens'] for a,b in zip(baseline,outputs)),
            mean_distance_m=mean(parsed) if parsed else None,max_distance_m=max(parsed) if parsed else None,
            above_development_05m=sum(d>.5 for d in parsed),per_input_mean_distance_m=distances))
        if variant=='optimized_pipe':
            serial=impromptu_outputs.get((campaign,block,'optimized_serial'))
            if serial is not None:
                impromptu_pipeline.append(dict(campaign=campaign,block=block,count=len(outputs),
                    exact_outputs=sum(a==b for a,b in zip(serial,outputs))))
    pairs=paired_changes(records)
    grouped={}
    for r in pairs:grouped.setdefault((r['model'],r['campaign'],r['before'],r['after']),[]).append(r)
    aggregates=[]
    for (model,campaign,before,after),rs in grouped.items():
        vals=[r['drain_reduction_pct'] for r in rs]
        aggregates.append(dict(model=model,campaign=campaign,before=before,after=after,
            pairs=len(rs),qualified_pairs=sum(r['qualified'] for r in rs),
            drain_reduction_median_pct=median(vals),drain_reduction_range_pct=[min(vals),max(vals)]))
    save(out/'analysis.json',dict(records=records,paired_changes=pairs,repair_pairs=repairs,
        paired_summary=aggregates,reused_requests=reused_requests,invalid_flows=invalid_flows,impromptu_pairs=impromptu_pairs,
        impromptu_pipeline=impromptu_pipeline,
        sources=sources,script_sha256=sha(Path(__file__))))
    final_campaign={'simlingo':'baseline_simlingo_retry_20261111',
        'minddrive':'baseline_minddrive_clock_20261111','impromptu':'baseline_impromptu_retry_v2_20261111'}
    lines=['# 完整服务收益与执行归因','','## 当前配对结果','',
        '以下减少比例按同一块内的比值取中位；完整流采用FIFO处理所有输入，单位不是单帧推理延迟。执行门比较同产物回放，精度改变的保真度另表报告。','',
        '|模型|比较|完成配对|排空减少中位|配对范围|',
        '|---|---|---:|---:|---:|']
    for r in aggregates:
        if r['campaign']!=final_campaign.get(r['model'].split()[0]) or r['after']!='optimized_pipe':continue
        low,high=r['drain_reduction_range_pct'];label='原生同步→优化流水' if r['before']=='native_serial' else '优化同步→同产物流水'
        lines.append(f"|{r['model']}|{label}|{r['pairs']}/5|{r['drain_reduction_median_pct']:.2f}%|{low:.2f}–{high:.2f}%|")
    lines+=['','SafeAuto复用11/03完整三问请求认证：1824.72→1146.19ms，1.59×，0/299登记事件。Alpamayo仅完成首块：摄取优先超过既定5cm执行门后停止；同修复产物同步→流水及every2结果保留为单块证据。','','## 逐流账本','',
        '每条流从真实输入释放到CPU可用输出计时。以下逐次记录保留失败，不将不同模式/批次/未通过执行门的结果拼成交付加速。Alpamayo coverage去首1s，其余本包覆盖整个到达窗口。','',
        '|模型 / 批次|块|路径|门|输出|排空ms|平均发布响应ms|400ms%|500ms%|1000ms%|',
        '|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        cov=[f"{100*r['coverage'][b]:.2f}" if b in r['coverage'] else '—' for b in ['400','500','1000']]
        lines.append(f"|{r['model']} / {r['campaign']}|{r['block']}|{r['variant']}|{r['qualified']}|{r['outputs']}/{r['count']}|{r['drain_ms']:.1f}|{r['mean_response_ms']:.1f}|"+'|'.join(cov)+'|')
    lines+=['','## 同批配对增量','',
        '每一行只比较同批同块已完成路径；排空是完成该安排全部历史/输出工作的时间，Alpamayo节奏路径的输出数量另见上表。',
        '|模型 / 批次|块|变换|两端过门|排空减少%|平均响应减少%|400ms增量pp|500ms增量pp|',
        '|---|---:|---|---|---:|---:|---:|---:|']
    for r in pairs:
        gains=[f"{r['coverage_gain_pp'][b]:.2f}" if b in r['coverage_gain_pp'] else '—' for b in ['400','500']]
        lines.append(f"|{r['model']} / {r['campaign']}|{r['block']}|{r['before']} → {r['after']}|{r['qualified']}|{r['drain_reduction_pct']:.2f}|{r['response_reduction_pct']:.2f}|"+'|'.join(gains)+'|')
    lines+=['','## 独立块汇总','',
        '|模型 / 批次|变换|已完成配对|两端过门配对|排空减少中位%|范围%|',
        '|---|---|---:|---:|---:|---|']
    for r in aggregates:
        low,high=r['drain_reduction_range_pct']
        lines.append(f"|{r['model']} / {r['campaign']}|{r['before']} → {r['after']}|{r['pairs']}|{r['qualified_pairs']}|{r['drain_reduction_median_pct']:.2f}|{low:.2f}–{high:.2f}|")
    lines+=['','## 发布产物与合法性修复的独立比较','',
        '|块|共同目标|文字变化|XY逐值相同|超过5cm|平均XY偏离m|最大点偏离m|原版/修复模型ms|','|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in repairs:lines.append(f"|{r['block']}|{r['targets']}|{r['text_changes']}|{r['exact_xy']}|{r['over_5cm']}|{r['mean_xy_m']:.6f}|{r['max_xy_m']:.6f}|{r['native_model_ms']:.1f}/{r['repaired_model_ms']:.1f}|")
    lines+=['','## SafeAuto已有完整请求交付（11/03独立批次）','',
        '同批原生参照和冻结候选；本轮直接复用认证账本，不新增GPU。FP16是通过1%–5%预算的交付；FP4是未交付的候选。',
        '|配置|原生ms|候选ms|加速|事件/组|同时95%有限池上界|','|---|---:|---:|---:|---:|---:|']
    for r in reused_requests:
        lines.append(f"|{r['key']}|{r['native_ms']:.2f}|{r['mean_ms']:.2f}|{r['native_ms']/r['mean_ms']:.3f}×|{r['failures']}/{r['n']}|{100*r['upper_risk']:.3f}%|")
    if impromptu_pairs:
        lines+=['','## Impromptu同块原生与优化输出的相对偏离','',
            '复用既有六点轨迹平均距离定义；0.5m是既有开发阈值。本表是同块输出配对，不是新的留出资格认证。',
            '|块|路径|解析/目标|token相同|平均距离m|最大六点均距m|>0.5m目标|',
            '|---:|---|---:|---:|---:|---:|---:|']
        for r in impromptu_pairs:lines.append(f"|{r['block']}|{r['variant']}|{r['parsed_pairs']}/{r['count']}|{r['token_exact']}|{r['mean_distance_m']}|{r['max_distance_m']}|{r['above_development_05m']}|")
    if invalid_flows:
        lines+=['','## 计时账本不合格的流','',
            '以下原始结果保留，但不进入任何配对性能统计。输出回放通过不替代到达与计时核验。',
            '|模型|批次 / 块 / 路径|账本错误|输出执行门|','|---|---|---|---|']
        for r in invalid_flows:lines.append(f"|{r['model']}|{r['campaign']} / {r['block']} / {r['variant']}|{r['error']}|{r['execution_gate']}|")
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    if records:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        alp=[r for r in records if r['model']=='Alpamayo']
        if alp:
            variants=['upstream_serial','repaired_serial','repaired_pipe','every2','ingest_first']
            labels=['Published + sync','Repaired + sync','CPU pipeline','Every 2','Ingest first']
            fig,axes=plt.subplots(1,3,figsize=(11,3.3))
            for i,v in enumerate(variants):
                rs=[r for r in alp if r['variant']==v]
                for ax,field in zip(axes,['drain_ms','400','500']):
                    vals=[r['drain_ms']/1000 if field=='drain_ms' else 100*r['coverage'][field] for r in rs]
                    if vals:
                        ax.bar(i,median(vals),color='#0072b2',alpha=.3)
                        for r,value in zip(rs,vals):ax.scatter(i+(r['block']-2)*.04,value,color='#0072b2',marker='o' if r['qualified'] else 'x')
            for ax in axes:
                ax.set_xticks(range(5),labels,rotation=30,ha='right');ax.grid(axis='y',alpha=.2)
            axes[0].set_ylabel('Stream drain time (s)')
            axes[1].set_ylabel('Time within 400 ms budget (%)');axes[2].set_ylabel('Time within 500 ms budget (%)')
            fig.tight_layout();fig.savefig(out/'alpamayo_attribution.pdf');fig.savefig(out/'alpamayo_attribution.png',dpi=160)
        plot_records=[r for r in records if r['campaign']==final_campaign.get(r['model'].split()[0])]
        models=sorted({r['model'] for r in plot_records})
        if models:
            fig,axes=plt.subplots(1,len(models),figsize=(3.5*len(models),3.5),squeeze=False)
            variants=['native_serial','optimized_serial','optimized_pipe']
            for ax,model in zip(axes[0],models):
                for i,v in enumerate(variants):
                    rs=[r for r in plot_records if r['model']==model and r['variant']==v]
                    if not rs:continue
                    ax.bar(i,median(r['drain_ms']/1000 for r in rs),color=['#777777','#56b4e9','#0072b2'][i],alpha=.45)
                    for r in rs:ax.scatter(i+(r['block']-2)*.04,r['drain_ms']/1000,color='#222222',s=16,
                        marker='o' if r['qualified'] else 'x')
                ax.set_xticks(range(3),['Native sync','Optimized sync','CPU pipeline'],rotation=25,ha='right')
                label={'impromptu':'Impromptu','minddrive':'MindDrive',
                    'simlingo description':'SimLingo: description','simlingo direct':'SimLingo: direct'}[model]
                ax.set_title(label);ax.set_ylabel('Stream drain time (s)');ax.grid(axis='y',alpha=.2)
            fig.tight_layout();fig.savefig(out/'program_attribution.pdf');fig.savefig(out/'program_attribution.png',dpi=160)
    print(json.dumps(dict(streams=len(records),repair_pairs=len(repairs),invalid_flows=len(invalid_flows))))

if __name__=='__main__':main()
