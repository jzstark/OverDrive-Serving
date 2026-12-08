"""Summarize paid E1 measurements and post-hoc E3 scores without changing them."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from toolbox_supervisor import save


def read(path):return json.loads(path.read_text())


def summaries(results):
    groups=defaultdict(list)
    for r in results:groups[r['method']].append(r)
    output={}
    for method,rs in groups.items():
        hits=[r['first_within_2pct']['cost_s'] for r in rs if r['first_within_2pct']]
        all_costs=[r['first_within_2pct']['cost_s'] if r['first_within_2pct'] else math.inf for r in rs]
        costs=median(all_costs)
        traces={tuple((t['key'],t.get('selected'),t['status']) for t in r['trace']) for r in rs}
        final_hits=sum(bool(r['curve'] and r['curve'][-1]['qualified'] and r['curve'][-1]['held_regret']<=.02) for r in rs)
        output[method]=dict(replays=len(rs),unique_traces=len(traces),first_hit_count=len(hits),
                            median_first_cost_s=costs if math.isfinite(costs) else None,
                            conditional_median_first_cost_s=median(hits) if hits else None,
                            final_hit_count=final_hits,
                            median_query_cost_s=median(sum(t['cost_s'] for t in r['trace']) for r in rs),
                            controller_s=sum(r['controller_s'] for r in rs),
                            merge_events=sum(e['kind']=='merge_and_reopen' for r in rs for e in r['details'].get('events',[])))
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    progress=read(a.root/'supervisor/progress.json');results=read(a.root/'replay/results.json')
    stats=summaries(results);table=[r for r in progress if r['phase']=='table']
    confirmation=read(a.root/'confirmation/finished.json') if (a.root/'confirmation/finished.json').exists() else None
    summary=dict(methods=stats,processes=len(progress),table_processes=len(table),
                 statuses=dict(Counter(r['status'] for r in progress)),qualified=sum(r.get('qualified',False) for r in table),
                 paid_collection_s=sum(r['wall_s'] for r in progress),confirmation=confirmation,
                 scope='Two independent process blocks; replay seeds are policy trajectories, not additional GPU trials.')
    save(a.out/'summary.json',summary)
    lines=['# MindDrive medium-space measurement and search results','',
           f"The campaign collected {len(table)} table processes across two independent blocks, plus {len(progress)-len(table)} pilot processes. Collection cost was {summary['paid_collection_s']:.1f} s. {summary['qualified']} table observations passed the registered numerical development gate.",'',
           '| Method | First hit / replays | Median first-hit cost (s) | Final hit / replays | Distinct query traces |',
           '|---|---:|---:|---:|---:|']
    for method,row in stats.items():
        cost='not reached' if row['median_first_cost_s'] is None else f"{row['median_first_cost_s']:.1f}"
        lines.append(f"| {method} | {row['first_hit_count']}/{row['replays']} | {cost} | {row['final_hit_count']}/{row['replays']} | {row['unique_traces']} |")
    lines+=['','A hit means the retained candidate passes the other block’s gate and lies within 2% of that block’s best qualified configuration. The median includes non-hits as censored observations; successful-run conditional medians are saved separately in summary.json. Collection cost and replay query cost are separate accounts.','',
            'Each policy receives one measurement block. The other block is used only after the policy returns; directions are then swapped. Ten policy seeds per direction do not create additional measured process blocks.']
    if confirmation:lines+=['',f"Fresh-process confirmations: {confirmation.get('completed',0)}/12 executed; total collection plus confirmation cost {confirmation.get('total_campaign_cost_s','unavailable')} s. Stop: {confirmation.get('stopped')}."]
    (a.out/'report.md').write_text('\n'.join(lines)+'\n')
    sources=[a.root/'supervisor/progress.json',a.root/'replay/results.json']
    if confirmation:sources.append(a.root/'confirmation/finished.json')
    save(a.out/'sources.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
