"""Inventory then retire only one owned, inactive H3 query compilation cache."""
import os
from pathlib import Path
import shutil

from g3_resume_search import save,sha


def cleanup_query_cache(task_root,cache,*,worker_exited,gpu_idle):
    root=Path(task_root).absolute();cache=Path(cache).absolute();parent=root/'cache'
    if (cache.parent!=parent or cache==parent or root.is_symlink() or parent.is_symlink()
            or cache.is_symlink() or cache.resolve().parent!=parent.resolve()):
        raise ValueError('cache cleanup requires a direct owned cache/<query> directory')
    if not worker_exited or not gpu_idle:
        return dict(status='retained_active_or_gpu_not_idle',path=str(cache))
    if not cache.exists():return dict(status='absent',path=str(cache))
    records=[]
    for directory,subdirs,files in os.walk(cache,followlinks=False):
        for name in list(subdirs):
            path=Path(directory)/name
            if path.is_symlink():
                records.append(dict(path=str(path.relative_to(cache)),kind='symlink',target=os.readlink(path)))
                subdirs.remove(name)
        for name in sorted(files):
            path=Path(directory)/name
            if path.is_symlink():records.append(dict(path=str(path.relative_to(cache)),kind='symlink',target=os.readlink(path)))
            else:records.append(dict(path=str(path.relative_to(cache)),kind='file',bytes=path.stat().st_size,sha256=sha(path)))
    manifest=root/(cache.name+'_cache_manifest.json')
    document=dict(cache=str(cache),entries=records,total_bytes=sum(r.get('bytes',0) for r in records),
        identity_policy='per-execution content hashes; cache names do not establish kernel identity')
    save(manifest,document)
    shutil.rmtree(cache)
    return dict(status='inventoried_and_removed',manifest=str(manifest),manifest_sha256=sha(manifest),bytes=document['total_bytes'])
