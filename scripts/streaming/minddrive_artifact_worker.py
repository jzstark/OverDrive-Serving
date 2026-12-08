"""Persist a measurement build, or restore it before the unchanged evaluator."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil


def inventory(root):
    return {str(p.relative_to(root)): dict(bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(root.rglob('*')) if p.is_file()}


def main():
    out = Path('/out/artifact')
    seed = Path('/artifact_seed')
    roots = {name:Path(os.environ[key]) for name,key in
             [('inductor','TORCHINDUCTOR_CACHE_DIR'),('triton','TRITON_CACHE_DIR')]}
    if seed.exists():
        expected = json.loads((seed/'manifest.json').read_text())
        for name, target in roots.items():
            assert inventory(seed/name) == expected[name]
            assert not target.exists()
            shutil.copytree(seed/name, target)
    runpy.run_path('/evaluator/reference_evaluator.py', run_name='__main__')
    # Export after measurement, without concurrent cache reads during inference.
    manifests = {name:inventory(path) for name,path in roots.items()}
    assert sum(r['bytes'] for files in manifests.values() for r in files.values()) < 2*2**30
    out.mkdir()
    for name, path in roots.items():
        shutil.copytree(path, out/name)
    (out/'manifest.json').write_text(json.dumps(manifests, indent=2))
    (out/'restore.json').write_text(json.dumps(dict(restored=seed.exists())))


if __name__ == '__main__':
    main()
