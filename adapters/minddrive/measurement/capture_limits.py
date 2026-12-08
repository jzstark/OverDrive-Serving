"""Fixed resource guard for the 200-tick development capture."""
from pathlib import Path
import shutil

GIB=1024**3


def validate_space(available_bytes, captured_bytes, before_start=False):
    required=(43 if before_start else 25)*GIB
    if available_bytes < required:
        raise RuntimeError('insufficient capture space; retain partial evidence')
    if captured_bytes > 18*GIB:
        raise RuntimeError('capture exceeded registered 18 GiB budget; retain partial evidence')


def check(directory, before_start=False):
    path=Path(directory)
    used=sum(p.stat().st_size for p in path.rglob('*.pt'))
    validate_space(shutil.disk_usage(path).free,used,before_start)
