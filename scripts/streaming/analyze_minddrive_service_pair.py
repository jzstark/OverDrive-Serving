"""Summarize the registered raw-input pair; no reclassification of quality."""
import argparse
import json
from pathlib import Path
import statistics
import hashlib
import subprocess
import torch
from experiment_utils import compare, save, sha256


def percentile(values, fraction):
    data = sorted(values)
    position = (len(data)-1)*fraction
    lo = int(position)
    hi = min(lo+1, len(data)-1)
    return data[lo]+(data[hi]-data[lo])*(position-lo)


def distribution(values):
    return dict(n=len(values), p50=statistics.median(values), p99=percentile(values,.99), maximum=max(values))


def best_configs(directory):
    cache = directory/'inductor_cache'
    return {str(p.relative_to(cache)):json.loads(p.read_text()) for p in sorted(cache.rglob('*.best_config'))}


def config_comparison(a, b):
    common = sorted(a.keys() & b.keys())
    rows = []
    for name in common:
        left, right = a[name], b[name]
        selected_a = {k:v for k,v in left.items() if k not in ('time_taken_ms','configs_hash','found_by_coordesc')}
        selected_b = {k:v for k,v in right.items() if k not in ('time_taken_ms','configs_hash','found_by_coordesc')}
        rows.append(dict(path=name, contents_equal=left==right, selected_equal=selected_a==selected_b,
                         left=left, right=right))
    return dict(left_count=len(a),right_count=len(b),only_left=sorted(a.keys()-b.keys()),
                only_right=sorted(b.keys()-a.keys()), pairs=rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs', nargs=2, type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args=parser.parse_args()
    assert percentile([0,10],.99)==9.9 and distribution([1,2,3])['p50']==2
    assert config_comparison({'a':dict(X=1,time_taken_ms=2)}, {'a':dict(X=1,time_taken_ms=3)})['pairs'][0]['selected_equal']
    assert not config_comparison({'a':dict(X=1)}, {'a':dict(X=2)})['pairs'][0]['selected_equal']
    summaries=[]
    for run in args.runs:
        complete=json.loads((run/'complete.json').read_text())
        rows=json.loads((run/'records.json').read_text())
        checks=json.loads((run/'checks.json').read_text())
        assert len(rows)==complete['measured_frames']==420
        validation=[r for r in checks if r['phase']=='validate']
        assert len(validation)==20 and all(r[k] for r in validation for k in ('input_exact','kwargs_exact','context_exact'))
        assert all(r[k]['exact'] for r in validation for k in ('before','output','control','after'))
        measured=[r for r in checks if r['phase']=='measure']
        assert len(measured)==441 and all(r.get('own',r.get('final'))['exact'] for r in measured)
        table={case:{stage:distribution([r['ns'][stage]/1e6 for r in rows if r['case']==case])
                     for stage in rows[0]['ns']} for case in complete['cases']}
        paired={}
        for case in complete['cases']:
            pairs=[]
            for repeat in range(3):
                native=statistics.median(r['ns']['service'] for r in rows if r['case']=='native' and r['round']==repeat)
                candidate=statistics.median(r['ns']['service'] for r in rows if r['case']==case and r['round']==repeat)
                pairs.append(100*(1-candidate/native))
            paired[case]=pairs
        deltas={case:json.loads((run/(case+'_vs_native.json')).read_text()) for case in complete['cases'] if case!='native'}
        summaries.append(dict(run=str(run), table_ms=table, paired_service_saving_pct=paired, differences_from_native=deltas,
                              native_validation=20, measured_outputs_exact=420, final_states_exact=21,
                              head=Path(str(run)+'_head.txt').read_text().strip()))
    caches=config_comparison(*(best_configs(r) for r in args.runs))
    references=[torch.load(r/'reference.pt', map_location='cpu', weights_only=False) for r in args.runs]
    cross={}
    for case in references[0]['outputs']:
        pairs=[compare(a,b) for a,b in zip(references[0]['outputs'][case], references[1]['outputs'][case])]
        final=compare(references[0]['final'][case], references[1]['final'][case])
        cross[case]=dict(outputs_exact=sum(r['exact'] for r in pairs), count=len(pairs),
                         max_abs=max(r['max_abs'] for r in pairs), final_exact=final['exact'])
    scripts=[subprocess.check_output(['git','show',s['head']+':scripts/streaming/minddrive_service_pair.py']) for s in summaries]
    assert scripts[0]==scripts[1]
    assert Path(str(args.runs[0])+'_image.txt').read_text()==Path(str(args.runs[1])+'_image.txt').read_text()
    capture=args.capture
    assert (capture/'status.txt').read_text().strip()=='RUN_EXIT=0'
    assert json.loads((capture/'capture_complete.json').read_text())['frames']==20
    sources=[p for run in args.runs for p in [run/'complete.json',run/'records.json',run/'checks.json',run/'model_identity.json',run/'cache_files.json']]
    result=dict(runs=summaries,best_config_comparison=caches,cross_process=cross,
                measurement_script_sha256=hashlib.sha256(scripts[0]).hexdigest(),
                sources={str(p):sha256(p) for p in sources},
                scope='serial control-ready service, 20 unique development ticks, not closed-loop quality')
    save(args.out.with_suffix('.json'),result)
    lines=['# MindDrive 部署设置下的完整服务配对','',
           '同一批20个原始在线tick，两次独立进程，每配置两轮预热、三轮计时。保留24线程、no_grad、原生autocast；线程2和inference_mode单列。',
           '时间从原始传感器已就绪算到PID控制就绪，包括JPEG q20、路线、预处理、H2D及模型。无CARLA渲染/队列/IPC，不含控制就绪后的评分查询与调试落盘。','',
           '配置是逐项叠加的：token_once把重复token注册移到初始化；camera6再把六相机准备并行；half再加显式视觉半精度；compile再加整视觉编译。threads2和inference分别只在camera6上改变线程数或执行模式，未叠加half/compile。','',
           '| 配置 | CPU中位 A/B (ms) | 模型中位 A/B (ms) | 完整中位 A/B (ms) | 完整p99 A/B (ms) | 相对native配对省时范围 |',
           '|---|---:|---:|---:|---:|---:|']
    for case in json.loads((args.runs[0]/'complete.json').read_text())['cases']:
        def pair(stage,stat):
            return '/'.join('%.2f'%s['table_ms'][case][stage][stat] for s in summaries)
        savings=[x for s in summaries for x in s['paired_service_saving_pct'][case]]
        lines.append('|%s|%s|%s|%s|%s|%.2f–%.2f%%|'%(case,pair('cpu','p50'),pair('model_sync','p50'),pair('service','p50'),pair('service','p99'),min(savings),max(savings)))
    equal=sum(r['selected_equal'] for r in caches['pairs'])
    contents=sum(r['contents_equal'] for r in caches['pairs'])
    lines+=['','每个进程20次原生完整路径核验通过；合计840次计时输出和42次最终模型历史/RNG/PID与自身预热参考一致。CPU改写对native的输出、控制和最终状态也逐值一致。数值候选与native的差异另存，尚未获得驾驶质量资格。',
            '', '两进程采用同一计时代码和镜像；跨进程输出逐值一致数：'+str({k:v['outputs_exact'] for k,v in cross.items()})+'（每配置20）。最终历史/RNG/PID一致性：'+str({k:v['final_exact'] for k,v in cross.items()})+'。',
            '',f"缓存保留完整内容；共有{len(caches['pairs'])}个同名best_config，{contents}个全文相同、{equal}个选中kernel参数相同。只在一侧出现的文件数：{len(caches['only_left'])}/{len(caches['only_right'])}。具体参数和元数据见JSON；不能由哈希不同直接判断数值不同。",'',
            'p99每进程每配置只有60次调用、20个不同输入，是本次短开发片段的描述，不是全场景尾部保证。此处为串行回放，不能用于解释旧流水中的CPU/GIL争用。', '',
            '原始数据：'+', '.join(str(r) for r in args.runs)]
    args.out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(runs=len(summaries), measured_outputs=840, best_configs=len(caches['pairs']), selected_equal=equal)))


if __name__=='__main__':
    main()
