"""Prepare, hash and syntax-check E1 jobs. Never launches a GPU process."""
import argparse
import json
from pathlib import Path
import random
import shutil

from search_space_ledger import ROOT, OUT, digest
from medium_minddrive_job import program
from interaction_minddrive_records import build
from search_space_batch import snapshot, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    manifest = json.loads((OUT/'space_manifest.json').read_text())
    for name, sha in manifest['source_sha256'].items():
        if digest(ROOT/name) != sha:
            raise ValueError('changed E0 source: '+name)
    out.mkdir(parents=True, exist_ok=False)
    source = snapshot(out/'source')
    scripts = source/'scripts/streaming'
    binding = out/'binding'; binding.mkdir()
    (binding/'program.py').write_text('# Nested read-only candidate mount.\n')
    for src, dst in [('image_execution.py', 'image_execution.py'), ('execution.py', 'token_execution.py')]:
        shutil.copy2(source/'adapters/minddrive'/src, binding/dst)
    original = ROOT/'runs/streaming/agent_search_v3_authorized_20261103/minddrive_task.json'
    task = json.loads(original.read_text())
    # Keep historical profiles out of a cold-start search task.
    task.pop('phase_costs', None)
    task['source'] = str(binding)
    task['evaluation']['command'] = [v for v in task['evaluation']['command'] if v!='--profile']
    evaluator = out/'numeric_evaluator.py'
    build(scripts/'agent_minddrive_evaluate.py', evaluator)
    for mount in task['evaluation']['mounts']:
        if mount[1].startswith('/evaluator/'):
            mount[0] = str(evaluator if mount[1].endswith('/agent_minddrive_evaluate.py') else scripts/Path(mount[0]).name)
        if not Path(mount[0]).exists():
            raise ValueError('missing mount '+mount[0])
    task['evaluation']['timeout'] = 840
    save(out/'task.json', task)
    rows = manifest['alternatives'][manifest['selected']]['candidates']
    programs = out/'programs'; programs.mkdir()
    for row in rows:
        text = program(row['options'])
        compile(text, row['key'], 'exec')
        (programs/(row['key']+'.py')).write_text(text)
    # Cross factor levels without inspecting latency or gate results.
    pilot_values = [(0,0,0,0,24,32), (0,0,0,1,24,32),
                    (1,1,1,0,2,1), (1,1,1,1,2,1),
                    (1,3,0,0,24,1), (1,3,0,1,24,1),
                    (0,6,1,0,2,32), (0,6,1,1,2,32)]
    by_values = {tuple(r['values']):r for r in rows}
    jobs = dict(pilot=[], table=[])
    mapping = []
    def job(row, phase, block):
        name = f'{phase}_b{block}_{row["key"]}'
        mapping.append(dict(name=name, phase=phase, block=block, candidate=row['key']))
        return dict(name=name, command=['python',str(scripts/'medium_minddrive_job.py'),
                    '--task',str(out/'task.json'),'--options',json.dumps(row['options']),
                    '--out',str(out/name)], cwd=str(ROOT),
                    env=dict(PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'), timeout_s=900)
    for vals in pilot_values:
        jobs['pilot'].append(job(by_values[vals], 'pilot', -1))
    for block in (0,1):
        order = list(rows); random.Random(121100+block).shuffle(order)
        order.sort(key=lambda r:r['key']!=rows[0]['key'])
        jobs['table'] += [job(row, 'table', block) for row in order]
    for phase, entries in jobs.items(): save(out/(phase+'_jobs.json'), entries)
    save(out/'mapping.json', mapping)
    tracked = [OUT/'space_manifest.json', OUT/'constraint_sources.json', OUT/'protocol.md',
               out/'task.json', evaluator, out/'pilot_jobs.json',out/'table_jobs.json',
               out/'mapping.json',source/'source_manifest.json', original]
    # Capture and immutable upstream source are mounted, not copied into the paper.
    external = {}
    for host,guest,_ in task['evaluation']['mounts']:
        path = Path(host)
        if guest in ('/inputs', '/opt/MindDrive', '/opt/MindDrive/Bench2DriveZoo/team_code'):
            for f in sorted(path.rglob('*')):
                if f.is_file() and (guest=='/inputs' or f.suffix in ('.py','.json','.yaml','.yml')):
                    external[str(f)] = digest(f)
    freeze = dict(status='prepared_not_run', protocol_version='E1-20261112-v1',
        jobs={k:len(v) for k,v in jobs.items()}, programs=len(rows), gpu_launches=0,
        source_sha256={str(p):digest(p) for p in tracked}, input_source_sha256=external,
        program_sha256={p.name:digest(p) for p in sorted(programs.glob('*.py'))},
        gpu_budget_s=43200, query_budget=64, cost_budget_s=7200,
        query_blocks=[0,1], scoring_block='1-query_block; never supplied to the policy',
        seeds=list(range(10)), repeat_limit=1)
    save(out/'freeze.json', freeze)
    print(json.dumps(dict(out=str(out), jobs=freeze['jobs'], programs=len(rows),
                         external_files=len(external), gpu_launches=0)))


if __name__=='__main__': main()
