"""Verified, process-local NVIDIA user libraries matching the loaded kernel."""
import hashlib
import json
import os
from pathlib import Path
import re


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def kernel_driver():
    text=Path('/proc/driver/nvidia/version').read_text()
    match=re.search(r'\b(\d{3}\.\d+\.\d+)\b',text)
    if not match:raise ValueError('cannot identify loaded NVIDIA kernel driver')
    return match.group(1)


def verify_runtime(path):
    manifest=json.loads(Path(path).read_text())
    if kernel_driver()!=manifest['kernel_driver_version']:
        raise ValueError('loaded NVIDIA kernel differs from frozen runtime')
    for name,expected in manifest['source_sha256'].items():
        if sha(name)!=expected:raise ValueError('driver runtime identity changed: '+name)
    for name,target in manifest.get('symlink_targets',{}).items():
        if not Path(name).is_symlink() or str(Path(name).resolve())!=target:
            raise ValueError('driver runtime link changed: '+name)
    if set(manifest['environment'])!={'PATH','LD_LIBRARY_PATH'}:
        raise ValueError('unexpected runtime environment fields')
    return manifest


def runtime_environment(path):
    manifest=verify_runtime(path)
    return dict(manifest['environment'],OVERDRIVE_RUNTIME_MANIFEST=str(Path(path).resolve()))


def worker_environment():
    """Keep the original worker defaults unless a frozen repair is requested."""
    overrides={}
    if os.environ.get('OVERDRIVE_RUNTIME_MANIFEST'):
        overrides=runtime_environment(os.environ['OVERDRIVE_RUNTIME_MANIFEST'])
    return dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
        **{'LD_LIBRARY_PATH':'/home/stark/Tools/anaconda3/lib',**overrides})
