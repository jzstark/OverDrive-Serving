"""Persistent CPU-only canonicalizer in the existing LlamaFactory environment."""
import base64
import contextlib
import io
import os
import json
import sys
from PIL import Image
from transformers import AutoProcessor
from adapters.impromptu.golden import UpstreamInputContract


def main():
    with contextlib.redirect_stdout(sys.stderr):
        processor=AutoProcessor.from_pretrained(os.environ['OVERDRIVE_QWEN_PROCESSOR'],use_fast=False,local_files_only=True)
        contract=UpstreamInputContract(processor)
    print(json.dumps(dict(ready=True)),flush=True)
    for line in sys.stdin:
        r=json.loads(line)
        with contextlib.redirect_stdout(sys.stderr),Image.open(r['source_image']) as image:
            c=contract.canonical(r['prompt'],r['target_text'],image.convert('RGB'))
            buffer=io.BytesIO();c['image'].save(buffer,format='PNG')
        print(json.dumps(dict(input_ids=c['input_ids'],image_png_sha256=c['image_png_sha256'],
            image=base64.b64encode(buffer.getvalue()).decode())),flush=True)

if __name__=='__main__':main()
