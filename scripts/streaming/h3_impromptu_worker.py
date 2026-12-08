"""H3 synchronous raw-image-to-output worker; model startup is query cost."""
import argparse
import base64
from copy import deepcopy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def canonical(contract,record):
    from PIL import Image
    with Image.open(record['source_image']) as image:
        value=contract.canonical(record['prompt'],record['target_text'],image.convert('RGB'))
    if value['input_ids']!=record['input_ids'] or value['image_png_sha256']!=record['image_png_sha256']:
        raise ValueError('raw-to-canonical identity differs from frozen upstream inputs')
    return value


def cpu_server(spec):
    from transformers import AutoProcessor
    from adapters.impromptu.golden import UpstreamInputContract
    with contextlib.redirect_stdout(sys.stderr):
        processor=AutoProcessor.from_pretrained(spec['processor'],use_fast=False,local_files_only=True)
        contract=UpstreamInputContract(processor)
    print(json.dumps(dict(ready=True)),flush=True)
    for line in sys.stdin:
        with contextlib.redirect_stdout(sys.stderr):
            value=canonical(contract,json.loads(line));buffer=io.BytesIO();value['image'].save(buffer,format='PNG')
        print(json.dumps(dict(input_ids=value['input_ids'],image_png_sha256=value['image_png_sha256'],
                              image=base64.b64encode(buffer.getvalue()).decode())),flush=True)


def timed_request(prepare,generate,publish,clock=time.monotonic_ns):
    start=clock();inputs=prepare();ready=clock();generated=generate(inputs);done=clock()
    value=publish(generated);end=clock()
    return value,dict(preparation_ms=(ready-start)/1e6,engine_ms=(done-ready)/1e6,
                      publication_ms=(end-done)/1e6,wall_ms=(end-start)/1e6)


def engine_config(spec,candidate):
    p=candidate['parameters']
    config=dict(model=spec['model'],trust_remote_code=True,dtype='bfloat16',gpu_memory_utilization=.8,
        max_model_len=4096,max_num_seqs=1,enforce_eager=False,enable_prefix_caching=True,
        limit_mm_per_prompt={'image':1})
    if p['precision']=='fp8':
        config.update(quantization='fp8',worker_extension_cls='vllm_toolbox_inspection.ToolboxInspection')
    if p['mode']=='ngram':
        config['speculative_config']=dict(method='ngram',num_speculative_tokens=p['spec_tokens'],
                                          prompt_lookup_min=p['lookup_min'],prompt_lookup_max=p['lookup_max'])
    return config


def execute(spec,candidate,out):
    from h3_impromptu_domain import native_failure,validate
    validate(candidate);reason=native_failure(candidate)
    out.mkdir(parents=True,exist_ok=False)
    if reason:
        save(out/'native_rejection.json',dict(reason=reason,gpu_initialized=False))
        raise ValueError(reason)
    import torch
    torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    start=time.monotonic();cpu=None;error_log=None;records=[];family=candidate['family']
    try:
        if family=='hf_native':
            from transformers import AutoProcessor,AutoModelForImageTextToText
            from adapters.impromptu.golden import UpstreamInputContract
            processor=AutoProcessor.from_pretrained(spec['processor'],use_fast=False,local_files_only=True)
            contract=UpstreamInputContract(processor)
            model=AutoModelForImageTextToText.from_pretrained(spec['model'],torch_dtype=torch.bfloat16,
                                                            local_files_only=True).to('cuda:0').eval()
            pad=processor.tokenizer.pad_token_id
            if pad is None:pad=processor.tokenizer.eos_token_id
            def prepare(record):
                value=canonical(contract,record)
                text=processor.tokenizer.decode(value['input_ids'],skip_special_tokens=False)
                inputs=processor(text=[text],images=[value['image']],return_tensors='pt').to('cuda:0')
                contract.validate_hf_ids(inputs.input_ids[0].tolist(),record['input_ids'])
                return inputs
            def generate(inputs):
                with torch.inference_mode():
                    output=model.generate(**inputs,do_sample=False,max_new_tokens=256,pad_token_id=pad)
                torch.cuda.synchronize()
                return output[0,inputs.input_ids.shape[1]:]
            def publish(output):
                tokens=output.tolist();text=processor.tokenizer.decode(tokens,skip_special_tokens=True)
                return dict(tokens=tokens,text=text)
            reset=lambda:None
            config=dict(model=spec['model'],dtype='bfloat16',device='cuda:0',do_sample=False,max_new_tokens=256,
                        attention='upstream default',autocast='none, matching existing HF deployment')
        else:
            from PIL import Image
            import vllm
            from vllm import LLM,SamplingParams
            error_log=(out/'canonicalizer.log').open('w')
            cpu=subprocess.Popen([spec['hf_python'],str(Path(__file__).resolve()),'--spec',spec['spec_path'],'--cpu-server'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=error_log,text=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
            def receive():
                if not select.select([cpu.stdout],[],[],120)[0]:raise TimeoutError('CPU canonicalizer')
                line=cpu.stdout.readline()
                if not line:raise RuntimeError('canonicalizer exited; inspect canonicalizer.log')
                return json.loads(line)
            if not receive().get('ready'):raise RuntimeError('canonicalizer startup identity')
            template=read(spec['template'])['tokens'] if candidate['parameters']['template'] else []
            config=engine_config(spec,candidate)
            llm=LLM(**deepcopy(config));params=SamplingParams(temperature=0.,max_tokens=256-len(template),skip_special_tokens=True)
            tokenizer=llm.get_tokenizer();prefix=tokenizer.decode(template,skip_special_tokens=True)
            if candidate['parameters']['precision']=='fp8':
                save(out/'quantization_modules.json',llm.collective_rpc('toolbox_model_identity'))
            def prepare(record):
                cpu.stdin.write(json.dumps(record)+'\n');cpu.stdin.flush();value=receive()
                if value['input_ids']!=record['input_ids'] or value['image_png_sha256']!=record['image_png_sha256']:
                    raise ValueError('canonicalizer response identity')
                return dict(prompt_token_ids=value['input_ids']+template,multi_modal_data={
                    'image':Image.open(io.BytesIO(base64.b64decode(value['image']))).convert('RGB')})
            def generate(prompt):return llm.generate([prompt],params,use_tqdm=False)[0].outputs[0]
            def publish(value):return dict(tokens=template+list(value.token_ids),text=prefix+value.text)
            def reset():
                llm.reset_prefix_cache();llm.llm_engine.reset_mm_cache()
        save(out/'identity.json',dict(candidate=candidate,config=config,torch=torch.__version__,
            engine_version=vllm.__version__ if family=='vllm' else __import__('transformers').__version__,
            timing_scope='raw JPEG preparation through tokens/text ready to publish',
            cache_policy='reset prefix/mm caches before each measured block, outside per-request timing, inside query cost',
            canonicalizer='persistent CPU subprocess, startup in query cost; IPC/PNG decode in request preparation' if cpu else 'HF in-process upstream input contract',
            inputs=[{k:r[k] for k in ('frame_id','scene_id','sample_id','source_image','source_image_sha256','image_png_sha256')}
                    for r in spec['records']],startup_s=time.monotonic()-start))
        for repeat in (-1,0,1):
            if repeat>=0:
                reset();save(out/f'cache_reset_{repeat}.json',dict(repeat=repeat,epoch=time.time(),
                    engine_cache_reset=family=='vllm',outside_request_timer=True))
            for index,record in enumerate(spec['records']):
                if family=='hf_native':torch.cuda.synchronize()
                value,timing=timed_request(lambda:prepare(record),generate,publish)
                row=dict(index=index,repeat=repeat,frame_id=record['frame_id'],scene_id=record['scene_id'],
                    sample_id=record['sample_id'],input_ids_sha256=hashlib.sha256(json.dumps(record['input_ids']).encode()).hexdigest(),
                    image_png_sha256=record['image_png_sha256'],**value,**timing)
                records.append(row);save(out/'records.json',records)
            print('H3_BLOCK',repeat,flush=True)
        save(out/'complete.json',dict(measured=2*len(spec['records']),warmup=len(spec['records'])))
    finally:
        if cpu is not None:
            if cpu.stdin:cpu.stdin.close()
            try:cpu.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cpu.terminate()
                try:cpu.wait(timeout=5)
                except subprocess.TimeoutExpired:cpu.kill();cpu.wait(timeout=5)
        if error_log:error_log.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--candidate',type=Path);parser.add_argument('--out',type=Path)
    parser.add_argument('--cpu-server',action='store_true');args=parser.parse_args()
    spec=read(args.spec);spec['spec_path']=str(args.spec.resolve())
    if args.cpu_server:cpu_server(spec)
    else:execute(spec,read(args.candidate),args.out)
