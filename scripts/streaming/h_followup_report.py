"""Read-only H-chain health: receipts only, never model or reserved outputs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

TERMINAL={'complete','blocked','partial','skipped'}


def load(path,errors):
    path=Path(path)
    if not path.exists():return {}
    try:return json.loads(path.read_text())
    except (OSError,ValueError) as error:
        errors.append(f'{path}: {type(error).__name__}');return {}


def choose(state,final):
    return final if final.get('status') in TERMINAL else state or final


def reason(value):
    return value.get('reason') or value.get('stop_reason') or value.get('error')


def age(value,now):
    stamp=value.get('heartbeat_epoch')
    return max(0.,now-stamp) if isinstance(stamp,(int,float)) else None


def collect(manifest,now=None):
    now=time.time() if now is None else now;errors=[];manifest=Path(manifest)
    plan=load(manifest,errors);chain=manifest.parent/'chain'
    state=load(chain/'state.json',errors);final=load(chain/'finished.json',errors);active=choose(state,final)
    report=dict(generated_epoch=now,generated_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),
        status=active.get('status','not_started'),current_stage=state.get('active_stage'),
        external_wait=state.get('external_queue'),heartbeat_age_s=age(state,now),
        chain_reason=reason(active),stages=[],tasks=[],final_results={},alerts=errors,
        chain_finished=final.get('status') in TERMINAL)
    if not report['chain_finished'] and report['heartbeat_age_s'] is not None and report['heartbeat_age_s']>180:
        errors.append('CHAIN HEARTBEAT STALE (>180 s); report does not kill or restart anything')
    for stage in plan.get('stages',[]):
        root=Path(stage['queue']);q=load(root/'queue.json',errors)
        qs=load(root/'state.json',errors);qf=load(root/'finished.json',errors);queue=choose(qs,qf)
        recorded=state.get('stages',{}).get(stage['id'],{})
        if recorded.get('status')=='blocked':queue=dict(queue,**recorded)
        report['stages'].append(dict(id=stage['id'],status=queue.get('status',recorded.get('status','waiting_preparation')),
            reason=reason(queue) or reason(recorded),resource=qs.get('resource'),heartbeat_age_s=age(qs,now)))
        for task in q.get('tasks',[]):
            checkpoint=load(task.get('state_path',str(Path(task['root'])/'state.json')),errors)
            terminal=load(task['terminal'],errors);value=choose(checkpoint,terminal)
            queued=queue.get('tasks',{}).get(task['id'],{})
            metrics=max((value,queued),key=lambda r:r.get('total_cost_s',r.get('cost_s',0.)))
            status=value.get('status',queued.get('status','pending'))
            if terminal.get('status') not in TERMINAL and qs.get('task')==task['id'] and qs.get('status')=='waiting_resources':status='waiting_resources'
            if terminal.get('status') not in TERMINAL and queue.get('status')=='blocked':status='blocked'
            selected=value.get('selected') or {}
            # Paid receipts can precede the last heartbeat when a runner crashes.
            # Do not use H4 segment receipts as complete256 qualifications.
            queries=metrics.get('query_count')
            if stage['id']=='h1' or stage['id'].startswith('h2_'):
                prefix=load(Path(task['root'])/'prefix.json',errors).get('rows',[])
                paid=load(Path(task['root'])/'paid.json',errors)
                rows=prefix+[item.get('row',item) for item in paid] if isinstance(paid,list) else prefix
                queries=max(queries or 0,len(rows))
                eligible=[r for r in rows if r.get('qualified') and isinstance(r.get('loss'),(int,float))]
                if not selected and eligible:selected=min(eligible,key=lambda r:r['loss'])
            scope='SafeAuto development 256' if stage['id']=='h4' else 'Impromptu development' if stage['id'].startswith('h3') else 'SafeAuto development 32'
            if stage['id'] in ('confirmation','census'):scope=stage['id']+' (independent final measurement)'
            report['tasks'].append(dict(stage=stage['id'],id=task['id'],status=status,
                queries=queries,
                cost_s=metrics.get('total_cost_s',metrics.get('cost_s')),
                selected_loss_ms=selected.get('loss'),measurement_scope=scope,
                reason=reason(value) or reason(queued) or (reason(queue) if status=='blocked' else None) or (reason(qs.get('resource',{})) if status=='waiting_resources' else None),heartbeat_age_s=age(value,now),
                state_path=task.get('state_path',str(Path(task['root'])/'state.json')),terminal=task['terminal']))
            if stage['id'] in ('confirmation','census') and terminal:
                summaries=terminal.get('summary',terminal.get('results',{}))
                fields=('execution_confirmed','original_32_zero_event_gate','event_counts','blocks','median_ms','median_ratio','population','events','event_rate','accepted','status')
                report['final_results'][stage['id']]=dict(status=terminal.get('status'),reason=reason(terminal),
                    cost_s=terminal.get('total_cost_s',terminal.get('cost_s')),
                    results={k:{f:v[f] for f in fields if f in v} for k,v in summaries.items()})
    return report


def text(value):
    if value is None:return '—'
    if isinstance(value,float):return f'{value:.2f}'
    return str(value).replace('|','/').replace('\n',' ')


def markdown(report):
    lines=['# H1–H4 execution health','',f"Updated: {report['generated_utc']}",
        f"Chain: **{text(report['status'])}**; current stage: {text(report['current_stage'])}; heartbeat age: {text(report['heartbeat_age_s'])} s."]
    if report['external_wait']:lines+=['',f"External wait: {json.dumps(report['external_wait'],ensure_ascii=False)}"]
    if report['chain_reason']:lines+=['',f"Chain reason: {text(report['chain_reason'])}"]
    lines+=['']+[f'**ALERT: {text(a)}**' for a in report['alerts']]
    lines+=['','Development 32 and development 256 losses are different measurements; do not rank them together. Costs are cumulative per task; H4 pilot/search share the same method budget.','',
        '| Stage | Status | Reason / resource |','|---|---|---|']
    for stage in report['stages']:lines.append(f"| {stage['id']} | {stage['status']} | {text(stage['reason'] or stage['resource'])} |")
    lines+=['','| Task | Status | Queries | Cost (s) | Selected (ms) | Measurement | Heartbeat age (s) | Reason |','|---|---|---:|---:|---:|---|---:|---|']
    for row in report['tasks']:
        lines.append('| '+' | '.join(text(row[k]) for k in ('id','status','queries','cost_s','selected_loss_ms','measurement_scope','heartbeat_age_s','reason'))+' |')
    for name,value in report['final_results'].items():lines+=['',f'## {name}', '', '```json',json.dumps(value,indent=2,ensure_ascii=False),'```']
    return '\n'.join(lines)+'\n'


def write_report(manifest,out,now=None):
    report=collect(manifest,now);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    files={'health.json':json.dumps(report,indent=2,ensure_ascii=False)+'\n','health.md':markdown(report)}
    if report['chain_finished']:files['report.md']=files['health.md']
    for name,body in files.items():
        path=out/name;temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(body);temporary.replace(path)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();write_report(args.manifest,args.out)
