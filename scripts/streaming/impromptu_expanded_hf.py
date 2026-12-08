"""HF reference on frozen canonical inputs; verify the deployed input contract."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir()
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText
    from PIL import Image
    from adapters.impromptu.golden import UpstreamInputContract
    meta=json.loads((a.inputs/'manifest.json').read_text());torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    processor=AutoProcessor.from_pretrained(meta['processor_path'],use_fast=False,local_files_only=True)
    contract=UpstreamInputContract(processor);model_path='/home/stark/overdrive_data/golden/impromptu_mini_v1/model_view'
    start=time.monotonic();model=AutoModelForImageTextToText.from_pretrained(model_path,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda:0').eval()
    (a.out/'identity.json').write_text(json.dumps(dict(torch=torch.__version__,model=model_path,dtype='bfloat16',load_s=time.monotonic()-start,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        contract=meta['contract'],scope='canonical inputs; reference native HF, no template or quantization'),indent=2))
    pad=processor.tokenizer.pad_token_id
    if pad is None:pad=processor.tokenizer.eos_token_id
    records=[]
    with torch.inference_mode():
        for repeat in (-1,0,1):
            for index,row in enumerate(meta['frames']):
                fid=row['frame_id'];record=json.loads((a.inputs/f'frame_{fid}.json').read_text());image_path=a.inputs/f'frame_{fid}.png'
                assert hashlib.sha256(image_path.read_bytes()).hexdigest()==record['image_png_sha256']
                text=processor.tokenizer.decode(record['input_ids'],skip_special_tokens=False)
                with Image.open(image_path) as image:inputs=processor(text=[text],images=[image.convert('RGB')],return_tensors='pt').to('cuda:0')
                contract.validate_hf_ids(inputs.input_ids[0].tolist(),record['input_ids'])
                torch.cuda.synchronize();start=time.monotonic_ns()
                output=model.generate(**inputs,do_sample=False,max_new_tokens=256,pad_token_id=pad)
                torch.cuda.synchronize();ms=(time.monotonic_ns()-start)/1e6
                tokens=output[0,inputs.input_ids.shape[1]:].tolist();text=processor.tokenizer.decode(tokens,skip_special_tokens=True)
                records.append(dict(index=index,repeat=repeat,frame_id=fid,scene_id=row['scene_id'],tokens=tokens,text=text,wall_ms=ms))
                (a.out/'records.json').write_text(json.dumps(records,indent=2))
                if index%20==0:print('HF',repeat,index,round(ms,2),flush=True)
    (a.out/'complete.json').write_text(json.dumps(dict(measured=sum(r['repeat']>=0 for r in records))))


if __name__=='__main__':main()
