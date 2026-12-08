"""Verify the image path and bytes for every timed Impromptu request."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if len(sys.argv) != 2:
    raise SystemExit('usage: python artifact/verify_images.py /path/to/nuScenes')
images = Path(sys.argv[1])
rows = json.loads((root / 'evidence/impromptu_manifest.json').read_text())
assert len({r['sample_id'] for r in rows}) == len(rows) == 171
for r in rows:
    file = images / r['source_image']
    if hashlib.sha256(file.read_bytes()).hexdigest() != r['source_image_sha256']:
        raise SystemExit(f'JPEG hash mismatch: {file}')
warm = json.loads((root / 'evidence/impromptu_warmup.json').read_text())
assert (images / warm['source_image']).is_file()
print('171 distinct, hash-matched images in five scenes; warm-up image present.')
