"""Report the preregistered feedback-only repair pair, separately from search."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();sources={}
    def read(path):
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    labels={'ordinary':'plain','overdrive':'structured'}
    launches={key:read(args.run/key/'launch.json') for key in labels}
    left,right=launches.values()
    for field in ('model','reasoning_effort','task','sources','limits','mode','controller_version'):
        if left[field]!=right[field]:raise ValueError('unmatched '+field)
    for key,style in labels.items():
        if launches[key]['feedback_style']!=style:raise ValueError('wrong feedback arm')
    # Initial prompts must differ only in the actual failure payload and clock.
    prompts=[read(args.run/key/'turn_00/prompt.txt') for key in labels]
    for prompt in prompts:
        prompt[2]['content']['first_difference']='<feedback ablation>'
        prompt[-1]['content']['remaining_wall_s']='<clock>'
    if prompts[0]!=prompts[1]:raise ValueError('initial prompts differ beyond feedback')
    completed={labels[key]:read(args.run/key/'complete.json') for key in labels}
    declarations={label:read(Path(data['selected']['candidate'])/'declaration.json')
                  for label,data in completed.items()}
    confirmation=read(args.run/'confirmation/complete.json')
    report=dict(scope='one controlled case; matched guidance, feedback-only intervention',
        matched_fields_verified=True,completed=completed,declarations=declarations,
        confirmation=confirmation,sources=sources)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    lines=['# 结构化反例单因素试点（2026-11-01）','',
        '两侧均使用OverDrive提示、同一源码/成本/模型/限额，仅首个分歧反馈不同。程序核对launch字段和首轮提示，除反例字段及运行时余额外相同。错误是预先注入的跨请求随机processor缓存；非自然失败率实验。','',
        '|反馈|核验次数|通过次数|token|搜索秒|','|---|---:|---:|---:|---:|']
    for label,data in completed.items():
        lines.append('|%s|%d|%d|%d|%.2f|'%(label,data['queries'],sum(r.get('exact',False) for r in data['results']),data['tokens'],data['wall_s']))
    lines+=['','|独立确认|ms|输出/状态/RNG一致|','|---|---:|---|']
    for row in confirmation['results']:
        lines.append('|%s|%.2f|%s|'%(labels.get(row['label'],row['label']),row['mean_ms'],row['exact']))
    lines+=['','两侧均一次核验完成修复，没有观察到修复查询数的节省。plain删除错误缓存并改写停止检查；structured将缓存限制到确定性预处理前缀，继续执行原随机翻转。后者在本次独立确认中保留了更多性能收益；具体候选声明及哈希见JSON。',
        '单个错误、每侧一个搜索：报告能否修复及实际费用，不据此估计总体修复成功率或宣称结构化反馈必然更优。两组确认结果不回流搜索，原始目录名ordinary/overdrive仅为确认脚本的兼容标签；实际两侧方法提示相同。',
        'token仍为事后软限，超额完整计入；全部输入是既有开发来源，不生成独立场景统计证书。']
    args.out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(matched=True,all_exact=confirmation['all_exact'])))


if __name__=='__main__':main()
