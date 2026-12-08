"""Bind training-only factor proposals to independent full-request runs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--proposals', type=Path, required=True)
    p.add_argument('--tag', default='')
    a=p.parse_args(); root=a.root.resolve(); proposals=json.loads(a.proposals.read_text())
    if a.tag and not a.tag.replace('_','').isalnum(): raise ValueError('invalid tag')
    destination=root/(a.tag+'confirmation_jobs.json')
    if destination.exists(): raise FileExistsError(destination)
    selected=[]; seen=set()
    for proposal in proposals['proposals']:
        if proposal['status']!='supported' or proposal['context']!='exact': continue
        choices=tuple(proposal['choices'])
        if choices in seen: continue
        seen.add(choices); selected.append((proposal['design'],list(choices)))
    template=json.loads((root/'pilot_jobs.json').read_text())[0]
    jobs=[]; identities=[]
    # The uniform NF4 reference was fastest in the registered calibration.
    for repeat in range(2):
        for design,choices in [('nf4_reference',['nf4']*32)]+selected:
            name=f'{a.tag}confirm_{design}_{repeat}'
            path=root/(name+'_choices.json'); save(path,choices)
            job=copy.deepcopy(template); job['name']=name
            cmd=job['command'];cmd[cmd.index('--out')+1]=str(root/name)
            cmd[cmd.index('--layer-choices')+1]=str(path)
            assert '--layer-profile-output' not in cmd
            jobs.append(job); identities.append(dict(name=name,design=design,repeat=repeat,choices=choices))
    save(destination,jobs)
    save(root/(a.tag+'confirmation_manifest.json'),dict(proposal_file=str(a.proposals.resolve()),
        proposal_sha256=hashlib.sha256(a.proposals.read_bytes()).hexdigest(),jobs=identities,
        selection='supported exact-context proposals; duplicates removed; no heldout ranking',
        quality_reference='registered initial FP16 complete request',timing_reference='NF4 in each new process block'))
    print(json.dumps(dict(jobs=len(jobs),selected=[d for d,c in selected])))


if __name__=='__main__':main()
