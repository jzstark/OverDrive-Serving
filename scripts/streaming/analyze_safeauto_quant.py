"""Paired latency, memory, and output diagnostics; no statistical qualification."""
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runs/streaming/safeauto_quant_20261102'
OUT = ROOT/'findings/streaming/safeauto_quant_20261102'


def control(text):
    values = {}
    for key in ('Speed','Course'):
        matches = re.findall(key+r'\s*:\s*([-+]?\d+(?:\.\d+)?)',text)
        if len(matches)!=1:
            return None
        values[key] = float(matches[0])
    return values


def main():
    sources = {}
    def read(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    complete = read(RUN/'complete.json')
    spec = read(RUN/'source/spec.json')
    conversation = {str(r['id']):r for r in json.loads(Path(spec['conversation']).read_text())}
    measured = {}
    table = []
    for execution in complete['executions']:
        if execution['returncode']!=0:
            continue
        name = execution['name']; folder = RUN/name
        rows = [r for r in read(folder/'records.json') if r['phase']=='measure']
        measured[name] = {(r['sample_id'],r['repeat']):r for r in rows}
        refs = measured['native_query']
        decode_calls = sum(sum(p['decoder']['decode_calls'] for p in r['parts']) for r in rows)
        decode = sum(sum(p['decoder']['decode_gpu_ms'] for p in r['parts']) for r in rows)
        prefill = sum(sum(f['gpu_ms'] for p in r['parts'] for f in p['decoder']['prefills']) for r in rows)
        checks = []
        for r in rows:
            ref = refs[r['sample_id'],r['repeat']]
            actual,base,truth = [control(t) for t in (r['answers'][2],ref['answers'][2],
                conversation[r['sample_id']]['conversations'][5]['value'])]
            checks.append(dict(sample_id=r['sample_id'],repeat=r['repeat'],
                exact_answers=sum(a==b for a,b in zip(r['tokens'],ref['tokens'])),
                pixels_rng_exact=all(r[k]==ref[k] for k in ('pixels','rng_before','rng_after')),
                answers=r['answers'],reference_answers=ref['answers'],parsed=actual,
                abs_difference_vs_fp16={k:abs(actual[k]-base[k]) for k in actual} if actual and base else None,
                abs_error_vs_annotation={k:abs(actual[k]-truth[k]) for k in actual} if actual and truth else None))
        row = dict(name=name,full_ms=mean(r['wall_ms'] for r in rows),
            first_three_ms=mean(r['wall_ms'] for r in rows if r['sample_id']!='12'),
            fourth_ms=mean(r['wall_ms'] for r in rows if r['sample_id']=='12'),
            prefill_ms=prefill/len(rows),decode_ms=decode/len(rows),decode_calls=decode_calls/len(rows),
            decode_ms_per_call=decode/decode_calls,
            exact_answers=sum(c['exact_answers'] for c in checks),answers=len(rows)*3,
            pixels_rng_exact=sum(c['pixels_rng_exact'] for c in checks),requests=len(rows),
            parsed_controls=sum(c['parsed'] is not None for c in checks),checks=checks,
            loaded_memory=read(folder/'loaded_memory.json'),setup=read(folder/'complete.json'),
            process_wall_s=execution['wall_s'])
        if (folder/'quantization.json').exists():row['quantization']=read(folder/'quantization.json')
        table.append(row)
    pairs = {}
    for left,right in [('nf4_query','nf4_confirmation'),('nf4_query','nf4_no_prefix'),('native_query','native_confirmation')]:
        if left in measured and right in measured:
            pairs[left+'__'+right] = dict(answers_exact=sum(sum(a==b for a,b in zip(r['tokens'],measured[right][key]['tokens']))
                for key,r in measured[left].items()),answers=24,
                pixels_rng_exact=sum(all(r[k]==measured[right][key][k] for k in ('pixels','rng_before','rng_after'))
                for key,r in measured[left].items()))
    by_name = {r['name']:r for r in table}
    confirmed = None
    if 'nf4_confirmation' in by_name:
        q,b = by_name['nf4_confirmation'],by_name['native_confirmation']
        confirmed = dict(speedup=b['full_ms']/q['full_ms'],saved_pct=100*(1-q['full_ms']/b['full_ms']),
            first_three_saved_pct=100*(1-q['first_three_ms']/b['first_three_ms']))
    result = dict(table=table,pairs=pairs,confirmed=confirmed,total_process_wall_s=complete['total_process_wall_s'],
        selection=complete['performance_preference'],qualification='four development clips only; no quality certificate',
        sources=sources)
    OUT.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# SafeAuto：强复用方案上的NF4量化（11/02）','',
        '四个既有开发片段，前三用于性能筛查、第四开发确认；请求级视频准备、三问greedy、视觉复用固定。只量化语言decoder的Linear，embedding/输出头/视觉/投影保持FP16。工具为bitsandbytes0.41 NF4 W4A16，并非FP8或Marlin。','',
        '|运行|完整请求ms|前三ms|第四ms|prefill ms|decode ms|decode次数|FP16匹配答案|加载后分配GiB|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"|{r['name']}|{r['full_ms']:.2f}|{r['first_three_ms']:.2f}|{r['fourth_ms']:.2f}|{r['prefill_ms']:.2f}|{r['decode_ms']:.2f}|{r['decode_calls']:.1f}|{r['exact_answers']}/{r['answers']}|{r['loaded_memory']['allocated_bytes']/2**30:.2f}|")
    if confirmed:
        lines += ['',f"独立确认相对同期强方案 **{confirmed['speedup']:.3f}×，省时{confirmed['saved_pct']:.2f}%**。前三片段省时{confirmed['first_three_saved_pct']:.2f}%。与旧原生数字不串乘。",
            '', f"代价分解：decode {b['decode_ms']:.2f}→{q['decode_ms']:.2f}ms，prefill {b['prefill_ms']:.2f}→{q['prefill_ms']:.2f}ms。量化主要加速decode，同时增加prefill成本；必须保留跨轮KV的收益，不能只按权重压缩倍数预测端到端加速。",
            '', '## 输出诊断','',
            '|开发片段|相对FP16 Speed绝对差|相对FP16 Course绝对差|量化Speed标注误差|量化Course标注误差|',
            '|---|---:|---:|---:|---:|']
        for c in by_name['nf4_confirmation']['checks']:
            if c['repeat']!=0:continue
            d,e=c['abs_difference_vs_fp16'],c['abs_error_vs_annotation']
            if d and e:lines.append(f"|{c['sample_id']}|{d['Speed']:.3f}|{d['Course']:.3f}|{e['Speed']:.3f}|{e['Course']:.3f}|")
            else:lines.append(f"|{c['sample_id']}|解析失败|—|—|—|")
        lines += ['', '原始标注单位，未转换为轨迹距离或闭环驾驶分数。完整文本变化、FP16标注误差和所有重复见JSON；四片段不作为独立质量证书。']
    lines += ['', '## 复用、重复与成本','']
    for name,pair in pairs.items():lines.append(f"- {name}：答案{pair['answers_exact']}/{pair['answers']}一致，像素/RNG {pair['pixels_rng_exact']}/8一致。")
    lines += ['',f"模型进程总费用{complete['total_process_wall_s']:.2f}s；量化转换计入load，具体conversion_s见JSON。完整FP16模型加载后转换，因此加载峰值并非直接加载打包权重的峰值；稳态分配单列。",
        '', 'FP8在当前Torch2.0.1环境没有dtype支持，本批不升级环境。首次NF4合成测试发现已在GPU的Params4bit.to不触发量化；显式初始化后通过解量化参考、重复和RNG检查，未在测试通过前执行模型计时。失败与源码保留。',
        '', '历史草稿来源核查见`safeauto_temporal_source_audit_20261102.json`：现有四目标片段没有已验证的相邻帧输出对，历史片段标注无窗口起止/节拍；没有将编号相邻算成时间相邻。本批不生成未经登记的新流。',
        '', f'原始记录：`{RUN.relative_to(ROOT)}`。重建：`python scripts/streaming/analyze_safeauto_quant.py`。本轮是人工引入已有工具的开发实验，不是Agent首次发现。']
    OUT.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(confirmed=confirmed,pairs=pairs),indent=2))


if __name__=='__main__':main()
