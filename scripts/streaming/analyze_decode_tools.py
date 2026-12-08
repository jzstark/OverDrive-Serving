"""Recompute bounded decode-tool results from the paid worker records."""
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

ROOT=Path(__file__).resolve().parents[2]
PATTERN=re.compile(r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')


def trajectory(text):
    return [(float(a),float(b)) for a,b in PATTERN.findall(text)]


def error(a,b):
    return mean(math.hypot(x-u,y-v) for (x,y),(u,v) in zip(a,b)) if len(a)==len(b)==6 else None


def impromptu():
    root=ROOT/'runs/streaming/impromptu_decode_tools_20261101_v3'
    end=json.loads((root/'complete.json').read_text())
    runs=json.loads((root/'executions.json').read_text())
    ref=json.loads((root/'query_0/records.json').read_text())
    ref={r['index']:r for r in ref if r['repeat']==0}
    template=json.loads((root/'template.json').read_text())['tokens']
    frames=json.loads((ROOT/'findings/streaming/impromptu_minimal_inputs.json').read_text())['frames']
    truth=[trajectory(f['extras']['target_text']) for f in frames]
    hf_path=ROOT/'runs/streaming/impromptu_template_control_v2/references.json'
    hf=json.loads(hf_path.read_text())
    assert len(hf)==len(frames)==12
    table=[];sources={}
    for run in runs:
        if run['returncode']:
            table.append(dict(**run,failed=True));continue
        path=root/run['suffix']/'records.json';data=json.loads(path.read_text())
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        assert len(data)==36
        first=[r for r in data if r['repeat']==0]
        assert [r['index'] for r in first]==list(range(12))
        metrics=[]
        for row in first:
            t=trajectory(row['text']);b=trajectory(ref[row['index']]['text'])
            metrics.append(dict(index=row['index'],trajectory=t,to_baseline=error(t,b),
                to_truth=error(t,truth[row['index']]),baseline_to_truth=error(b,truth[row['index']]),
                to_historical_hf=error(t,hf[row['index']]['trajectory'])))
        log=(root/(run['suffix']+'.log')).read_text(errors='replace')
        memory=re.search(r'Model loading took ([0-9.]+) GiB',log)
        times=[r.get('engine_timing',{}) for r in data]
        times=[t for t in times if all(t.get(k) is not None for k in
               ('arrival_time','first_token_time','finished_time'))]
        table.append(dict(**run,mean_ms=mean(r['wall_ms'] for r in data),
            model_load_gib=float(memory.group(1)) if memory else None,
            engine_ttft_ms=mean((t['first_token_time']-t['arrival_time'])*1000 for t in times) if times else None,
            engine_after_first_ms=mean((t['finished_time']-t['first_token_time'])*1000 for t in times) if times else None,
            tokens_exact=sum(r['tokens']==ref[r['index']]['tokens'] for r in first),
            historical_hf_tokens_exact=sum(r['tokens']==hf[r['index']]['tokens'] for r in first),
            trajectory_exact=sum(trajectory(r['text'])==trajectory(ref[r['index']]['text']) for r in first),
            parsed_six=sum(len(trajectory(r['text']))==6 for r in first),
            repeat_exact=sum(r['tokens']==first[r['index']]['tokens'] for r in data),
            generated_tokens_mean=mean(r['generated_tokens'] for r in data),diagnostics=metrics,
            mean_gt_point_error_m=mean(m['to_truth'] for m in metrics if m['to_truth'] is not None)
                if any(m['to_truth'] is not None for m in metrics) else None,
            startup=json.loads((path.parent/'startup.json').read_text()),
            warmup=json.loads((path.parent/'warmup.json').read_text())))
    valid={r['suffix']:r for r in table if not r.get('failed')}
    gain=valid['baseline_confirmation']['mean_ms']/valid['selected_confirmation']['mean_ms']
    chosen=next(r for r in table if r['key']==end['selected'] and r['suffix'].startswith('query_'))
    chosen_records=json.loads((root/chosen['suffix']/'records.json').read_text())
    confirmed_records=json.loads((root/'selected_confirmation/records.json').read_text())
    chosen_tokens={r['index']:r['tokens'] for r in chosen_records if r['repeat']==0}
    result=dict(table=table,selected=end['selected'],confirmed_speedup=gain,
        baseline_template_matches=sum(r['tokens'][:63]==template for r in ref.values()),
        source_sha256=sources,total_wall_s=end['total_wall_s'],qualification=end['qualification'])
    result['selected_cross_process_exact_frames']=sum(r['tokens']==chosen_tokens[r['index']]
        for r in confirmed_records if r['repeat']==0)
    result['historical_hf_reference']=dict(path=str(hf_path),sha256=hashlib.sha256(hf_path.read_bytes()).hexdigest(),
        mean_gt_point_error_m=mean(error(r['trajectory'],truth[i]) for i,r in enumerate(hf)))
    recovery=json.loads((root/'recovery.json').read_text())
    result['recovery']=recovery
    result['failed_attempts']=[]
    paid=list(runs)
    prior=Path(recovery['prior'])
    while True:
        prior_runs=json.loads((prior/'executions.json').read_text())
        paid+=prior_runs
        result['failed_attempts'] += [dict(r,source=str(prior)) for r in prior_runs if r['returncode']]
        if not (prior/'recovery.json').exists():break
        prior=Path(json.loads((prior/'recovery.json').read_text())['prior'])
    result['cost_breakdown_s']=dict(
        successful_matrix=sum(r['wall_s'] for r in paid if r['returncode']==0 and r['suffix'].startswith('query_')),
        failed_inspection_attempts=sum(r['wall_s'] for r in paid if r['returncode']),
        all_confirmations=sum(r['wall_s'] for r in paid if r['returncode']==0 and not r['suffix'].startswith('query_')),
        final_confirmations=sum(r['wall_s'] for r in runs if not r['suffix'].startswith('query_')))
    result['main_table_timed_calls']=sum(36 for r in table if not r.get('failed'))
    result['all_paid_timed_calls']=sum(36 for r in paid if r['returncode']==0 and r['wall_s']>0)
    assert abs(sum(r['wall_s'] for r in paid)-end['total_wall_s'])<1e-5
    out=ROOT/'findings/streaming/impromptu_decode_tools_20261101'
    out.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Impromptu：强ngram基线上的模板与FP8组合','',
        '同一12开发输入、vLLM ngram16/窗口2–4；四格由共同Tool注册器产生，前两轮选择、第三轮评分，独立进程确认。模板直接移入prefill，不是验证推测。完整返回补回固定63token，生成上限相应扣除。','',
        '|配置/进程|平均ms|输出token一致/12|轨迹一致/12|生成token均值|本次补跑新增进程s|',
        '|---|---:|---:|---:|---:|---:|']
    for r in table:
        if r.get('failed'):
            lines.append('|'+r['key']+'/'+r['suffix']+'|失败|—|—|—|%.2f|'%r['wall_s']);continue
        lines.append('|%s/%s|%.2f|%d|%d|%.1f|%.2f|'%(r['key'],r['suffix'],r['mean_ms'],
            r['tokens_exact'],r['trajectory_exact'],r['generated_tokens_mean'],r['wall_s']))
    lines+=['',f'选中：{end["selected"]}。独立确认相对同期强基线速度{gain:.3f}×；总模型进程费用{end["total_wall_s"]:.2f}s。',
        f'选中配置跨查询/确认进程token一致：{result["selected_cross_process_exact_frames"]}/12。',
        f'本批基线前63token与冻结模板相同：{result["baseline_template_matches"]}/12。有限匹配不证明强制模板对未来输入等价。',
        '','输出/轨迹差异、六点解析、相对真值的距离与重复一致性见JSON。质量统计是既有开发输入上的诊断，未改门槛。量化覆盖见各FP8进程quantization_modules.json；初始化日志保留权重显存与KV分配。',
        '','本批完整四格均已付费，不声称节省搜索成本。复用旧成功记录的新增费用为0，原测量及所有失败/中间确认费用仍计入总量。费用包含加载、编译/Graph及预热；canonical输入计时不含原始传感器预处理。不与旧HF数字相乘。']
    lines+=['','|配置/进程|六点轨迹可解析/12|平均六点L2误差m|加载显存GiB（引擎日志）|',
            '|---|---:|---:|---:|']
    for r in table:
        if r.get('failed'):continue
        gt='缺失' if r['mean_gt_point_error_m'] is None else '%.4f'%r['mean_gt_point_error_m']
        mem='未知' if r['model_load_gib'] is None else '%.4f'%r['model_load_gib']
        lines.append('|%s/%s|%d|%s|%s|'%(r['key'],r['suffix'],r['parsed_six'],gt,mem))
    lines+=['','FP8的实际量化方法与参数dtype已从只读worker扩展取回。KV缓存配置仍为auto，不能仅因量化接口名包含KVCache便声称KV也已量化。']
    costs=result['cost_breakdown_s']
    lines+=['','实际费用：成功四格%.2fs；失败取证尝试%.2fs；所有确认%.2fs（含中间批次，最终两确认%.2fs）。'%(costs['successful_matrix'],costs['failed_inspection_attempts'],costs['all_confirmations'],costs['final_confirmations'])]
    lines+=[f'最终主表{result["main_table_timed_calls"]}次计时调用；连同中间确认，实际累计{result["all_paid_timed_calls"]}次。复用记录不重复计为新调用。']
    lines+=['','前两批FP8取证分别遇到V1旧apply_model入口不兼容、函数RPC序列化拒绝。最终使用本机支持的只读worker扩展和字符串RPC，不改变序列化安全设置。仅补跑缺失两格，成功两格沿用原记录；所有失败和中间确认费用计入总量，原目录保留。最终确认的引擎TTFT（含排队）和首token后时间见JSON；不称GPU纯prefill/decode时间。']
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('IMPROMPTU',end['selected'],gain)


def safeauto():
    root=ROOT/'runs/streaming/safeauto_prefix_kv_20261101'
    end=json.loads((root/'complete.json').read_text())
    executions=json.loads((root/'executions.json').read_text())
    ref=json.loads((root/'query_0/records.json').read_text())
    ref={(r['repeat'],r['sample_id']):r for r in ref if r['phase']=='measure'}
    table=[];sources={}
    for e in executions:
        assert e['returncode']==0
        path=root/e['suffix']/'records.json'
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        rows=[r for r in json.loads(path.read_text()) if r['phase']=='measure']
        assert len(rows)==8
        train=[r for r in rows if str(r['sample_id'])!='12']
        prefills=[p for r in rows for part in r['parts'] for p in part['decoder']['prefills']]
        exact={k:sum(r[k]==ref[r['repeat'],r['sample_id']][k] for r in rows)
               for k in ('tokens','pixels','rng_before','rng_after')}
        table.append(dict(**e,mean_ms=mean(r['wall_ms'] for r in train),
            held_ms=mean(r['wall_ms'] for r in rows if str(r['sample_id'])=='12'),
            exact=exact,prefills=prefills,reused_tokens=sum(p['reused'] for p in prefills),
            total_prefill_tokens=sum(p['length'] for p in prefills),
            prefill_gpu_ms=mean(sum(p['gpu_ms'] for part in r['parts'] for p in part['decoder']['prefills']) for r in rows),
            decode_gpu_ms=mean(sum(part['decoder']['decode_gpu_ms'] for part in r['parts']) for r in rows),
            peak_cuda_bytes=json.loads((path.parent/'complete.json').read_text())['peak_cuda_bytes']))
    result=dict(table=table,complete=end,sources=sources)
    out=ROOT/'findings/streaming/safeauto_prefix_kv_20261101'
    out.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# SafeAuto：跨轮实际输入前缀KV复用','',
        '四个既有开发片段；前三个选择、第四个只确认。保留随机翻转及重新分词，在展开后的实际embedding上比较公共前缀。prefill KV按请求清空；变化后缀重算。','',
        '|方案/进程|前三片段ms|第四片段ms|prefill GPU ms/请求|decode GPU ms/请求|复用位置/总prefill位置|token一致请求/8|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append('|%s/%s|%.2f|%.2f|%.2f|%.2f|%d/%d|%d|'%(r['key'],r['suffix'],
            r['mean_ms'],r['held_ms'],r['prefill_gpu_ms'],r['decode_gpu_ms'],
            r['reused_tokens'],r['total_prefill_tokens'],r['exact']['tokens']))
    lines+=['',f'共同核心选中{end["selected"]}，同期独立确认速度{end["confirmation_speedup"]:.3f}×。总模型进程费用{end["total_wall_s"]:.2f}s。',
        '','GPU事件只划分decoder阶段，完整服务另含准备、视觉、传输、前缀比较和CPU发射；三臂均使用相同事件记录。完整MLN/API链不在范围内。逐轮复用位置、像素与RNG核对、峰值显存见JSON。']
    if all(all(n==8 for n in r['exact'].values()) for r in table):
        lines+=['','五个进程40计时请求、120答案的token、实际像素及前后RNG全部与同期原生一致。']
    base,prep,kv=table[:3]
    lines+=['',
        '在查询配对中，跨轮KV相对仅准备复用再省时%.2f%%；decoder prefill从%.2fms降至%.2fms。复用位置占总prefill位置%.2f%%。'%(100*(1-kv['mean_ms']/prep['mean_ms']),prep['prefill_gpu_ms'],kv['prefill_gpu_ms'],100*kv['reused_tokens']/kv['total_prefill_tokens']),
        'PyTorch峰值allocated显存从%.3fGiB增至%.3fGiB；这是缓存换时间的实际代价，不等于整卡占用或reserved显存。'%(base['peak_cuda_bytes']/2**30,kv['peak_cuda_bytes']/2**30),
        '实际边界随本轮输入变化：有的轮次只保留82个位置，有的可复用1819–1836个位置。共同规则比较展开后的真实模型输入，不以整段文本相似或所有原始像素相同代替前缀验证。图像变换、分词和视觉编码仍执行，未通过跳过它们制造复用。',
        '','这是本开发范围内的逐值核验结果；适用检查和输出核验分开保留。候选事前按可能改变浮点路径登记，没有在运行前授予逐位保证。']
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('SAFEAUTO',end['selected'],end['confirmation_speedup'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('part',choices=['impromptu','safeauto'])
    args=p.parse_args()
    (impromptu if args.part=='impromptu' else safeauto)()
