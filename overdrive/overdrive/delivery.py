"""Delivery: theta, plan and the identity under which both were measured.

The identity pins the program (entry code and spec), the weights, the full
configuration, the backend source and build and the modules the engine actually
installed; it refers to the fidelity checks behind theta and the service
measurements behind the plan by hash. `serve` checks it before reusing any of
this evidence.
"""
import hashlib
import json
import os
from pathlib import Path

CACHE = Path(os.environ.get('OVERDRIVE_CACHE', Path.home() / '.cache' / 'overdrive'))


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def weights_identity(model_dir):
    """sha256 of every weight file, cached by (resolved path, size, mtime)."""
    model_dir = Path(model_dir)
    files = sorted(list(model_dir.glob('*.safetensors')) + list(model_dir.glob('*.bin')))
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / 'weights.json'
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    out = {}
    for f in files:
        real = f.resolve()
        st = real.stat()
        key = f'{real}:{st.st_size}:{st.st_mtime_ns}'
        if key not in cache:
            cache[key] = sha256_file(real)
        out[f.name] = cache[key]
    cache_file.write_text(json.dumps(cache, indent=1))
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def record(path, obj):
    """Write a JSON record and return its sha256."""
    data = json.dumps(obj, indent=1, sort_keys=True, default=str).encode()
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write(path, delivery):
    Path(path).write_text(json.dumps(delivery, indent=1, sort_keys=False) + '\n')


def read(path):
    return json.loads(Path(path).read_text())


def check(delivery, program, backend_cls, installed=None, build=None, weights=None):
    """Return a list of identity mismatches; empty means the evidence may be reused."""
    ident = delivery['identity']
    bad = []
    if program.identity() != ident['program']:
        bad.append('program (entry code or spec) changed')
    if backend_cls.source_identity() != ident['backend_source']:
        bad.append('backend source changed')
    if weights is not None and weights != ident['weights']:
        bad.append('weights changed')
    if build is not None and build != ident['build']:
        bad.append(f"backend build changed: {build} != {ident['build']}")
    if installed is not None and installed != ident['installed']:
        bad.append('engine installed different modules')
    return bad
