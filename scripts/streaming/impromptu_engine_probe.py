"""Single-request native vLLM Graph versus its stock ngram speculative path."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from dataclasses import asdict
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['native','ngram'],required=True)
    p.add_argument('--spec-tokens',type=int,default=16)
    p.add_argument('--lookup-min',type=int,default=2)
    p.add_argument('--lookup-max',type=int,default=4)
    p.add_argument('--source-manifest',type=Path)
    p.add_argument('--metrics',action='store_true')
    p.add_argument('--quantization',choices=['fp8'])
    p.add_argument('--template',type=Path)
    p.add_argument('--inputs',type=Path)
    p.add_argument('--frames',type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--fresh-input-blocks',action='store_true')
    p.add_argument('--nsys-request',action='store_true')
    p.add_argument('--sm-pair-bridge',type=Path)
    p.add_argument('--sm-membership-ptx',type=Path)
    p.add_argument('--sm-reverse',action='store_true')
    a=p.parse_args()
    assert a.spec_tokens > 0 and 0 < a.lookup_min <= a.lookup_max and a.repeats>0
    a.out.mkdir(parents=True,exist_ok=False)
    source_identity = None
    if a.source_manifest:
        source_identity = json.loads(a.source_manifest.read_text())
        for name, digest in source_identity['files'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
        (a.out/'source_manifest.json').write_text(a.source_manifest.read_text())
    else:
        assert not subprocess.check_output(['git','status','--porcelain']).strip()
    import vllm
    import torch
    from vllm import LLM,SamplingParams
    source=a.inputs or Path('/home/stark/overdrive_data/streams/impromptu/mini_vllm_inputs')
    manifest=json.loads((source/'manifest.json').read_text())
    selected=json.loads((a.frames or ROOT/'findings/streaming/impromptu_minimal_inputs.json').read_text())['frames']
    prompts=[];provenance=[]
    template = json.loads(a.template.read_text())['tokens'] if a.template else []
    for frame in selected:
        row=next(r for r in manifest['frames'] if r['source_row_index']==frame['extras']['source_row_index'])
        i=row['frame_id'];record=json.loads((source/('frame_%d.json'%i)).read_text())
        data=(source/('frame_%d.png'%i)).read_bytes()
        assert hashlib.sha256(data).hexdigest()==record['image_png_sha256']
        assert record['prompt']==frame['extras']['prompt']
        prompts.append(dict(prompt_token_ids=record['input_ids']+template,multi_modal_data={'image':Image.open(io.BytesIO(data)).convert('RGB')}))
        provenance.append(dict(frame_id=frame['frame_id'],source_row_index=record['source_row_index'],
            record_sha256=hashlib.sha256((source/('frame_%d.json'%i)).read_bytes()).hexdigest(),image_sha256=record['image_png_sha256']))
    config=dict(model='/home/stark/overdrive_data/golden/impromptu_mini_v1/model_view',trust_remote_code=True,
        dtype='bfloat16',gpu_memory_utilization=.80,max_model_len=4096,max_num_seqs=1,
        enforce_eager=False,enable_prefix_caching=True,limit_mm_per_prompt={'image':1})
    if a.metrics:config['disable_log_stats']=False
    if a.quantization:
        config['quantization']=a.quantization
    if a.quantization or a.nsys_request:
        config['worker_extension_cls']='vllm_toolbox_inspection.ToolboxInspection'
    if a.sm_pair_bridge:
        assert a.quantization and a.template and a.sm_membership_ptx
        config['worker_extension_cls']='impromptu_sm_worker.SMInspection'
    if a.mode=='ngram':config['speculative_config']=dict(method='ngram',num_speculative_tokens=a.spec_tokens,prompt_lookup_min=a.lookup_min,prompt_lookup_max=a.lookup_max)
    (a.out/'identity.json').write_text(json.dumps(dict(head=source_identity['base_head'] if source_identity else subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        vllm=vllm.__version__,torch=torch.__version__,python=sys.version,
        threads=torch.get_num_threads(),config=config,inputs=provenance,mode=a.mode,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        weights={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(config['model']).glob('*.safetensors')},
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True),
        template_tokens=template, template_sha256=hashlib.sha256(a.template.read_bytes()).hexdigest() if a.template else None,
        fresh_input_blocks=a.fresh_input_blocks,
        scope='precomputed canonical input; excludes CPU preparation; forced template is a behavior candidate'),indent=2))
    start=time.monotonic_ns()
    llm=LLM(**config);params=SamplingParams(temperature=0.,max_tokens=256-len(template),skip_special_tokens=True)
    tokenizer=llm.get_tokenizer()
    if a.quantization:
        (a.out/'quantization_modules.json').write_text(json.dumps(llm.collective_rpc('toolbox_model_identity'),indent=2))
    (a.out/'startup.json').write_text(json.dumps(dict(engine_init_ns=time.monotonic_ns()-start)))
    if a.sm_pair_bridge:
        llm.collective_rpc('sm_record')
        first=llm.generate([prompts[0]],params,use_tqdm=False)[0].outputs[0]
        llm.collective_rpc('sm_record',kwargs={'vision':True})
        second=llm.generate([prompts[1]],params,use_tqdm=False)[0].outputs[0]
        (a.out/'fixture_tokens.json').write_text(json.dumps([list(first.token_ids),list(second.token_ids)]))
        result=llm.collective_rpc('sm_probe',kwargs=dict(out=str(a.out/'worker_probe'),bridge=str(a.sm_pair_bridge),
            ptx=str(a.sm_membership_ptx),reverse=a.sm_reverse))
        (a.out/'complete.json').write_text(json.dumps(result));return
    references=[];records=[]
    start=time.monotonic_ns()
    for i,prompt in enumerate(prompts):
        value=llm.generate([prompt],params,use_tqdm=False)[0].outputs[0]
        references.append(dict(tokens=template+list(value.token_ids),text=tokenizer.decode(template,skip_special_tokens=True)+value.text))
    (a.out/'references.json').write_text(json.dumps(references,indent=2))
    (a.out/'warmup.json').write_text(json.dumps(dict(warmup_ns=time.monotonic_ns()-start)))
    if a.metrics:
        (a.out/'metrics_warmup.json').write_text(json.dumps([asdict(m) for m in llm.get_metrics()],indent=2))
    for repeat in range(a.repeats):
        if a.fresh_input_blocks:
            # Completed synchronous requests only. Keep native caching enabled
            # within the block, but remove the previous pass's image/prefix data.
            llm.reset_prefix_cache()
            llm.llm_engine.reset_mm_cache()
            (a.out/('cache_reset_%d.json'%repeat)).write_text(json.dumps(dict(
                repeat=repeat,epoch=time.time(),prefix=True,multimodal=True)))
        for i,prompt in enumerate(prompts):
            start=time.monotonic_ns();result=llm.generate([prompt],params,use_tqdm=False)[0];value=result.outputs[0]
            ms=(time.monotonic_ns()-start)/1e6
            metrics=result.metrics
            timing={k:getattr(metrics,k,None) for k in
                    ('arrival_time','first_scheduled_time','first_token_time','finished_time','time_in_queue')}
            row=dict(index=i,repeat=repeat,wall_ms=ms,tokens=template+list(value.token_ids),text=tokenizer.decode(template,skip_special_tokens=True)+value.text,
                finish_reason=value.finish_reason,stop_reason=value.stop_reason,
                cached_tokens=int(result.num_cached_tokens or 0),self_exact=template+list(value.token_ids)==references[i]['tokens'],
                generated_tokens=len(value.token_ids),forced_tokens=len(template),engine_timing=timing)
            records.append(row);(a.out/'records.json').write_text(json.dumps(records,indent=2))
        print('ENGINE_ROUND',a.mode,repeat,flush=True)
        if a.metrics:
            (a.out/('metrics_round_%d.json'%repeat)).write_text(json.dumps([asdict(m) for m in llm.get_metrics()],indent=2))
    if a.nsys_request:
        llm.collective_rpc('toolbox_profile_start')
        value=llm.generate([prompts[0]],params,use_tqdm=False)[0].outputs[0]
        llm.collective_rpc('toolbox_profile_stop')
        (a.out/'profile_output.json').write_text(json.dumps(dict(tokens=template+list(value.token_ids),
            self_exact=template+list(value.token_ids)==references[0]['tokens'])))
    (a.out/'complete.json').write_text(json.dumps(dict(records=len(records),self_exact=sum(x['self_exact'] for x in records))))


if __name__=='__main__':main()
