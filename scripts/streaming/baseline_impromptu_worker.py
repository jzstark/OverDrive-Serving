"""Raw JPEG to output with an isolated, measured upstream CPU canonicalizer."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import select
import subprocess
import time
from PIL import Image
from baseline_preparation import prepared_inputs
from flashdrive_phase_stream import coverage
from run_structure_cpu import ROOT,save,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variant',choices=['native_serial','optimized_serial','optimized_pipe'],required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((ROOT/'runs/streaming/interaction_20261103/impromptu_fresh_runtime/optimized.json').read_text())
    frames=json.loads(Path(cfg['frames_path']).read_text())['frames'];inputs=Path(cfg['inputs_dir'])
    manifest=json.loads((inputs/'manifest.json').read_text())
    lookup={r['source_row_index']:r['frame_id'] for r in manifest['frames']}
    records=[json.loads((inputs/f"frame_{lookup[f['extras']['source_row_index']]}.json").read_text()) for f in frames]
    assert len(records)==33
    for r in records:assert sha(Path(r['source_image']))==r['source_image_sha256']
    error_log=(a.out/'prepare.log').open('w')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    cpu=subprocess.Popen(['/home/stark/Tools/anaconda3/envs/impromptu/bin/python',str(ROOT/'scripts/streaming/baseline_impromptu_prepare.py')],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=error_log,text=True,env=env)
    def receive():
        if not select.select([cpu.stdout],[],[],120)[0]:raise TimeoutError('CPU canonicalizer')
        line=cpu.stdout.readline()
        if not line:raise RuntimeError('CPU canonicalizer exited; see prepare.log')
        return json.loads(line)
    try:
        assert receive()['ready']
        import vllm
        from vllm import LLM,SamplingParams
        template=[] if a.variant=='native_serial' else json.loads(Path(cfg['template']).read_text())['tokens']
        config=dict(model=cfg['model_view'],trust_remote_code=True,dtype='bfloat16',gpu_memory_utilization=.8,
            max_model_len=4096,max_num_seqs=1,enforce_eager=False,enable_prefix_caching=True,limit_mm_per_prompt={'image':1})
        if template:config.update(quantization='fp8',speculative_config=cfg['speculative_config'])
        llm=LLM(**config);params=SamplingParams(temperature=0.,max_tokens=256-len(template),skip_special_tokens=True)
        tokenizer=llm.get_tokenizer();prefix=tokenizer.decode(template,skip_special_tokens=True)
        save(a.out/'identity.json',dict(variant=a.variant,vllm=vllm.__version__,config=config,template=template,
            inputs=[dict(source_image=r['source_image'],sha256=r['source_image_sha256']) for r in records],
            scope='Published vLLM backend with our synchronous/streaming integration and upstream CPU input contract'))
        def prepare(i):
            r=records[i];cpu.stdin.write(json.dumps(r)+'\n');cpu.stdin.flush();c=receive()
            assert c['input_ids']==r['input_ids'] and c['image_png_sha256']==r['image_png_sha256']
            return dict(prompt_token_ids=c['input_ids']+template,multi_modal_data={'image':Image.open(io.BytesIO(base64.b64decode(c['image']))).convert('RGB')})
        def call(prompt):
            value=llm.generate([prompt],params,use_tqdm=False)[0].outputs[0]
            return dict(tokens=template+list(value.token_ids),text=prefix+value.text)
        def reset():
            llm.reset_prefix_cache();llm.llm_engine.reset_mm_cache()
        # Warm kernels, then take a fresh-cache reference in precisely the same order.
        call(prepare(0));reset()
        reference=[call(prepare(i)) for i in range(len(records))];save(a.out/'reference.json',reference);reset()
        period=500000000;origin=time.monotonic_ns()+50000000;preps=[];rows=[];outputs=[]
        feed=prepared_inputs(list(range(len(records))),period,origin,prepare,a.variant=='optimized_pipe',preps)
        try:
            for prompt,prep,_ in feed:
                begin=time.monotonic_ns();value=call(prompt);done=time.monotonic_ns()
                rows.append(dict(**prep,model_start_ns=begin-origin,publish_ns=done-origin,service_ns=done-begin,generated=True))
                outputs.append(value)
        finally:feed.close()
        exact=[x['tokens']==y['tokens'] for x,y in zip(outputs,reference)]
        result=dict(summary=dict(variant=a.variant,count=len(records),qualified=all(exact),exact=sum(exact),
            drain_ms=rows[-1]['publish_ns']/1e6,budgets={str(b):coverage(rows,period,len(records),b*1000000) for b in (500,750,1000,1500)}),
            rows=rows,outputs=outputs,preparations=preps)
        save(a.out/'result.json',result);print('IMPROMPTU_COMPLETE',json.dumps(result['summary']),flush=True)
        assert all(exact),'same-artifact fresh-cache output mismatch'
    finally:
        cpu.stdin.close()
        try:cpu.wait(timeout=10)
        except subprocess.TimeoutExpired:cpu.terminate();cpu.wait(timeout=10)
        error_log.close()

if __name__=='__main__':main()
