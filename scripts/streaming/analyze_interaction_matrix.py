"""Extract paid process blocks and full-configuration development checks."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import numpy as np
from analyze_safeauto_quant import control
from analyze_decode_tools import trajectory,error


def read(path):
    return json.loads(path.read_text())


def measured(part, path):
    if part=='minddrive':
        rows=read(path/'evaluation/records.json')['records']
        return [r for r in rows if r['repeat']>=0]
    rows=read(path/'records.json')
    return [r for r in rows if r.get('phase','measure')=='measure']


def checks(part,rows,reference):
    key=lambda r:(r['repeat'],r['index'] if part=='impromptu' else str(r['sample_id']))
    refs={key(r):r for r in reference}
    if len(rows)!=len(reference) or {key(r) for r in rows}!=set(refs):
        raise ValueError('incomplete or mismatched requests')
    exact=bounded=True;details=[]
    for row in rows:
        ref=refs[key(row)]
        if part=='safeauto':
            state=all(row[k]==ref[k] for k in ('pixels','rng_before','rng_after'))
            equal=state and row['tokens']==ref['tokens']
            a,b=control(row['answers'][2]),control(ref['answers'][2])
            delta=max(abs(a[k]-b[k]) for k in a) if a is not None and b is not None else None
            ok=state and row['tokens'][:2]==ref['tokens'][:2] and delta is not None and delta<=.5
        elif part=='impromptu':
            equal=row['tokens']==ref['tokens']
            delta=error(trajectory(row['text']),trajectory(ref['text']))
            ok=delta is not None and delta<=.5
        else:
            fields=('outputs','control','model_history','rng_before','rng_after','pid','route')
            equal=all(row[k]==ref[k] for k in fields)
            delta=None;ok=False
            raw,base=row.get('numeric_outputs'),ref.get('numeric_outputs')
            if raw is not None and base is not None and raw.keys()==base.keys():
                deviations=[]
                for name in raw:
                    a,b=np.asarray(raw[name],dtype=float),np.asarray(base[name],dtype=float)
                    if a.shape!=b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                        deviations.append(float('inf'));continue
                    deviations.append(float(np.sqrt(np.mean((a-b)**2))/max(1.,np.sqrt(np.mean(b*b)))))
                delta=max(deviations,default=float('inf'))
                command=max(abs(a-b) for a,b in zip(row['control'],ref['control']))
                ok=delta<=.01 and command<=.01 and all(row[k]==ref[k] for k in ('rng_before','rng_after','route'))
        exact &= equal;bounded &= ok
        details.append(dict(request=key(row),exact=equal,bounded=ok,delta=delta))
    return dict(exact=exact,bounded=bounded,checks=details)


def extract(root,part):
    catalog=read(root/(part+'_space.json'));mapping=read(root/(part+'_mapping.json'))
    progress=read(root/(part+'_supervisor/progress.json'))
    executions={r['name']:r for r in progress}
    references={}
    for entry in mapping:
        if entry['candidate']==catalog['reference'] and executions.get(entry['name'],{}).get('status')=='ok':
            references[entry['block']]=measured(part,root/entry['name'])
    output=[];hashes={}
    for entry in mapping:
        exe=executions.get(entry['name']);path=root/entry['name']
        if exe is None:continue
        row=dict(**entry,status=exe['status'],cost_s=exe.get('wall_s',0))
        if exe['status']=='ok' and entry['block'] in references:
            data=measured(part,path)
            row.update(loss=mean(r['wall_ms'] for r in data),**checks(part,data,references[entry['block']]))
            row['measured_s']=sum(r['wall_ms'] for r in data)/1000
            row['startup_and_other_s']=max(0,row['cost_s']-row['measured_s'])
            record=path/('evaluation/records.json' if part=='minddrive' else 'records.json')
            hashes[str(record)]=hashlib.sha256(record.read_bytes()).hexdigest()
            row['cost_details']={}
            for name in ('startup.json','warmup.json','complete.json'):
                if (path/name).exists():row['cost_details'][name]=read(path/name)
        else:
            row.update(loss=None,exact=False,bounded=False)
        output.append(row)
    return dict(catalog=catalog,rows=output,record_sha256=hashes,
                scope='known development inputs, process-level timing; not independent quality certification')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--part',required=True);a=p.parse_args()
    result=extract(a.run.resolve(),a.part)
    path=a.run/(a.part+'_table.json');path.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(part=a.part,processes=len(result['rows']),output=str(path))))


if __name__=='__main__':main()
