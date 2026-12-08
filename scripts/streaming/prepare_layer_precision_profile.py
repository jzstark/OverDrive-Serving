"""Freeze local-profile configurations before GPU observations."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); out = a.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    source = out/'source'; source.mkdir()
    hashes = {}
    for f in sorted((ROOT/'scripts/streaming').glob('*.py')):
        shutil.copy2(f, source/f.name)
        hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    spec = json.loads((ROOT/'runs/streaming/toolbox_20261030/safeauto_spec.json').read_text())
    spec['sample_ids'] = ['0', '3', '6']; save(out/'spec.json', spec)
    data = json.loads((ROOT/'findings/streaming/large_space_derivation_20261112/derivation.json').read_text())
    designs = data['layer_precision']['profile_designs']
    configs = {}
    for name, design in designs.items():
        for row, key in zip(design['rows'], design['bindings']):
            cfg = configs.setdefault(key, dict(choices=[row[f'L{i}'] for i in range(32)], designs=[]))
            cfg['designs'].append({'previous_layer':'previous', 'two_neighbors':'neighbors'}.get(name,name))
    jobs = []; pilot = []; rest = []
    def add(name, choices, role, ds=(), profiled=True, phase='rest', pair=None):
        choice_file=out/(name+'_choices.json'); save(choice_file, choices)
        cmd=['/home/stark/Tools/anaconda3/envs/safeauto/bin/python', str(source/'safeauto_layer_precision_worker.py'),
             '--out',str(out/name),'--spec',str(out/'spec.json'),'--options',json.dumps(dict(feature_reuse='on',prefix_kv='on')),
             '--request-video','--layer-choices',str(choice_file),'--bnb-stream-bridge',
             str(ROOT/'runs/streaming/tile_extended_20261102/bnb_stream_bridge.so')]
        if profiled: cmd += ['--layer-profile-output',str(out/name/'profile.json')]
        job=dict(name=name,command=cmd,cwd=str(ROOT),timeout_s=600,
                 env=dict(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                          TOKENIZERS_PARALLELISM='false',LD_LIBRARY_PATH='/home/stark/Tools/anaconda3/lib'))
        (pilot if phase=='pilot' else rest).append(job)
        jobs.append(dict(name=name,choices=choices,role=role,designs=list(ds),profiled=profiled,profile_pair=pair))
    uniforms = designs['unary']['bindings']
    for key in uniforms:
        cfg=configs[key]; name='train_'+key
        add(name+'_plain',cfg['choices'],'calibration',profiled=False,phase='pilot')
        add(name,cfg['choices'],'train',cfg['designs'],phase='pilot',pair=name+'_plain')
    for key,cfg in configs.items():
        if key not in uniforms: add('train_'+key,cfg['choices'],'train',cfg['designs'])
    rng=random.Random(121203); seen={tuple(c['choices']) for c in configs.values()}
    for i in range(8):
        while True:
            choices=[rng.choice(['fp16','nf4','fp4']) for _ in range(32)]
            if tuple(choices) not in seen: break
        seen.add(tuple(choices)); name=f'heldout_{i}'
        add(name+'_plain',choices,'heldout_timing',profiled=False)
        add(name,choices,'heldout',pair=name+'_plain')
    for key in uniforms:
        add('repeat_'+key,configs[key]['choices'],'noise')
    save(out/'manifest.json',dict(protocol='LGP-v1',gpu_budget_s=14400,jobs=jobs,source_sha256=hashes))
    save(out/'pilot_jobs.json',pilot); save(out/'rest_jobs.json',rest)
    print(json.dumps(dict(out=str(out),pilot=len(pilot),rest=len(rest),configs=len(configs))))


if __name__=='__main__': main()
