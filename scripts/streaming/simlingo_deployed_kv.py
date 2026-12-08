"""Deployment-context TF32/KV development comparison with a frozen prompt."""
import argparse
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import types

from simlingo_deployment_identity import ROOT, UPSTREAM, context, digest
sys.path.insert(0, str(ROOT/'harness/sdk'))
from avh_sdk.clock import now_ns
import numpy as np
import torch
from experiment_utils import clone, compare, save, sha256
from simlingo_kv_probe import CachedForward, synthetic


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tf32', type=int, choices=[0, 1], required=True)
    p.add_argument('--prompt', choices=['direct', 'description'], default='direct')
    p.add_argument('--description-full-no-kv', action='store_true')
    p.add_argument('--source-manifest', type=Path)
    p.add_argument('--planner-confirm', action='store_true')
    p.add_argument('--profile-only', action='store_true', help='Four development inputs; profile one warmed strong-path request')
    p.add_argument('--screen-four',action='store_true')
    p.add_argument('--chunk-greedy',type=int,choices=[4,8])
    p.add_argument('--unpacked-projections',action='store_true')
    p.add_argument('--weight-nf4',action='store_true')
    p.add_argument('--bnb-stream-bridge',type=Path)
    p.add_argument('--prefetch-ptx',type=Path)
    p.add_argument('--green-pair-bridge',type=Path)
    p.add_argument('--green-recapture',action='store_true')
    p.add_argument('--green-reverse',action='store_true')
    p.add_argument('--prefetch-mode',choices=['serial','overlap'],default='overlap')
    a = p.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.source_manifest:
        manifest = json.loads(a.source_manifest.read_text())
        assert all(sha256(ROOT/name) == digest for name,digest in manifest['files'].items())
        save(a.out/'source_manifest.json', manifest)
    else:
        assert not subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain']).strip()
    import extract_features as native
    os.environ['AVH_SIMLINGO_BASE_MODEL'] = str(native.BASE)
    os.environ['SAVE_PATH'] = str(a.out)+'/'
    assert not os.environ.get('AVH_SIMLINGO_DETERMINISTIC')
    assert not os.environ.get('AVH_SIMLINGO_DETERMINISM_MODE')
    from team_code.agent_simlingo import LingoAgent
    torch.set_num_threads(24)
    torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    with torch.inference_mode():
        save(a.out/'synthetic.json', synthetic())
    begin = now_ns()
    clock_pairs = [(now_ns(), now_ns()) for _ in range(10000)]
    clock_cost = (now_ns()-begin)/10000
    assert all(y >= x for x,y in clock_pairs)
    save(a.out/'clock_check.json', dict(pairs=10000, mean_pair_and_list_ns=clock_cost))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    agent = object.__new__(LingoAgent)
    load_start = now_ns()
    agent.setup(str(native.CHECKPOINT)+'+deployed_kv')
    costs = dict(model_load_ns=now_ns()-load_start)
    model, tok = agent.model, agent.tokenizer
    manifest = ROOT/'findings/streaming/cache_precision_quality_manifest.json'
    selection = json.loads(manifest.read_text())['simlingo']
    assert len(selection) == 64
    if a.description_full_no_kv:
        assert a.prompt == 'description' and a.tf32 == 1
    if a.prompt == 'description':
        assert a.tf32 == 1
        if not a.description_full_no_kv:
            selection = selection[::4]  # Four fixed frames from each existing development clip.
    if a.profile_only or a.screen_four:
        selection = selection[::max(1,len(selection)//4)]
    frames = len(selection)
    prompt = 'Predict the waypoints.' if a.prompt == 'direct' else 'What should the ego do next?'
    source = inspect.getsource(native.driving_input)
    assert source.count('What should the ego do next?') == 1
    ns = dict(native.driving_input.__globals__)
    exec(compile(source.replace('What should the ego do next?', prompt), '<frozen_prompt>', 'exec'), ns)
    save(a.out/'selection.json', selection)
    save(a.out/'weights.json', digest(model))
    timings, outputs, checks = [], {}, {}
    with torch.inference_mode():
        identity = dict(context=context(model), prompt=prompt,
            upstream_default_use_cot=agent.config.use_cot, scope=a.prompt+' prompt; GPU-ready only',
            checkpoint_sha256=sha256(native.CHECKPOINT), config_sha256=sha256(native.CONFIG),
            manifest_sha256=sha256(manifest), script_sha256=sha256(__file__),
            compiler=os.environ.get('CC'), triton_cache=os.environ.get('TRITON_CACHE_DIR'),
            repo_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            upstream_head=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip(),
            upstream_status=subprocess.check_output(['git','-C',str(UPSTREAM),'status','--porcelain'],text=True),
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True).strip())
        save(a.out/'model_identity.json', identity)
        examples = []
        for selected in selection:
            path = ROOT/selected['frames_file']
            row = json.loads(path.read_text())[selected['index']]
            assert sha256(path.parent/row['image']) == selected['image_sha256']
            ex = ns['driving_input'](row, path.parent, tok)
            examples.append(ex)
        torch.save([dict(ids=ex.prompt_inference.phrase_ids.cpu(), pixels=ex.camera_images.cpu(),
                         speed=ex.vehicle_speed.cpu(), target=ex.target_point.cpu(),
                         text=ex.prompt_inference.language_string) for ex in examples], a.out/'inputs.pt')
        llm = model.language_model
        original_forward, greedy = llm.forward, llm.greedy_sample
        observed = []
        def checked(embeddings, attention_mask=None, **kw):
            assert attention_mask is None or bool(attention_mask.bool().all())
            observed.append(embeddings.shape[1])
            return original_forward(embeddings, attention_mask=attention_mask, **kw)
        llm.forward = checked
        outputs['native'], native_calls = [], []
        for ex in examples:
            observed.clear()
            outputs['native'].append(clone(model(ex), 'cpu'))
            native_calls.append(observed.copy())
        save(a.out/'native_calls.json', native_calls)
        torch.save(outputs, a.out/'outputs.pt')
        llm.forward = original_forward
        # Pre-created events; checks, output copies and disk writes are outside timing.
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        def measure(mode, repeat, fn):
            rows = []
            for index, ex in enumerate(examples):
                torch.cuda.synchronize()
                begin = now_ns()
                start.record()
                value = fn(ex)
                end.record()
                end.synchronize()
                finish = now_ns()
                ck = compare(outputs[mode][index], clone(value, 'cpu'))
                rows.append(dict(index=index, wall_ms=(finish-begin)/1e6,
                                 gpu_span_ms=start.elapsed_time(end), check=ck))
                assert ck['exact'] and ck['finite'], (mode, index, ck)
            timings.append(dict(mode=mode, repeat=repeat, frames=rows))
            save(a.out/'timings.json', timings)
            print('ROUND', mode, repeat, round(float(np.median([r['wall_ms'] for r in rows])), 3), flush=True)
        warm_start = now_ns()
        for ex in examples:
            model(ex)
        costs['native_warmup_ns'] = now_ns()-warm_start
        for repeat in range(0 if a.profile_only or a.screen_four else 3):
            measure('native', repeat, model)
        build_start = now_ns()
        from simlingo_interference_probe import install_lora, install_position
        from strong_projection import install
        install_lora(model)
        if a.weight_nf4:
            assert a.unpacked_projections and a.bnb_stream_bridge
            from bnb_stream_bridge import install as stream_install
            from weight_quant_tool import replace_linears
            from quant_scale_precompute import install as scale_install
            from peft.tuners.lora.layer import Linear
            save(a.out/'bnb_bridge.json',stream_install(a.bnb_stream_bridge))
            loras=[m for m in llm.modules() if isinstance(m,Linear)]
            bases=torch.nn.ModuleList([m.base_layer for m in loras])
            save(a.out/'quantization.json',replace_linears(bases))
            save(a.out/'quant_scales.json',scale_install(bases))
            for layer,base in zip(loras,bases):layer.base_layer=base
        if a.prefetch_ptx:
            from weight_prefetch import LayerPrefetch
            prefetch_owner=LayerPrefetch(llm.model.base_model.model.model.layers,a.prefetch_ptx,a.prefetch_mode)
            save(a.out/'prefetch_identity.json',prefetch_owner.identity())
        position_owner = install_position(model)
        projection_owner = install(model, 'serial' if a.unpacked_projections else 'packed', torch.cuda.Stream())
        head = llm.model.base_model.model.lm_head
        head.forward = types.MethodType(lambda self, x: x.new_empty((*x.shape[:-1], 0)), head)
        outputs['common_eager'] = [clone(model(ex), 'cpu') for ex in examples]
        checks['common_eager'] = [compare(x,y) for x,y in zip(outputs['native'], outputs['common_eager'])]
        save(a.out/'checks.json', checks)
        torch.save(outputs, a.out/'outputs.pt')
        import simlingo_fixed_modules as fixed
        from strong_baseline_probe import capture
        fixed.capture = capture
        from transformers.models.qwen2 import modeling_qwen2 as qwen
        original_flash = qwen._flash_attention_forward
        def unpadded_flash(*args, **kwargs):
            kwargs['position_ids'] = None
            return original_flash(*args, **kwargs)
        qwen._flash_attention_forward = unpadded_flash
        stream = torch.cuda.Stream()  # Capture requires a non-default stream; replay is on the caller.
        encoder = model.vision_model.image_encoder.model
        pixels = examples[0].camera_images.reshape(-1,3,448,448).clone()
        extract = encoder.extract_feature
        vision = capture(lambda: extract(pixels), torch.cuda.Stream())
        encoder.extract_feature = lambda x: vision['output']
        banks = dict(no_kv=fixed.LanguageGraphs(model, stream))
        if not a.description_full_no_kv:
            banks['kv'] = CachedForward(llm, 'fixed_graph_language')
            banks['kv'].native = fixed.LanguageGraphs(model, stream)
        chunk=None
        if a.chunk_greedy:
            assert a.description_full_no_kv
            from chunked_greedy_graph import ChunkedGreedy
            chunk=ChunkedGreedy(llm,original_forward,a.chunk_greedy)
        def activate(mode):
            bank = banks[mode]
            llm.forward = bank
            if mode == 'kv':
                def generate(*args, **kwargs):
                    bank.reset()
                    value = greedy(*args, **kwargs)
                    bank.generation = False
                    return value
                llm.greedy_sample = generate
            else:
                llm.greedy_sample = chunk if chunk is not None else greedy
        def predict(ex):
            pixels.copy_(ex.camera_images.reshape(pixels.shape))
            vision['graph'].replay()
            return model(ex)
        for mode in banks:
            activate(mode)
            outputs[mode] = []
            calls = []
            for ex in examples:
                banks[mode].calls = []
                outputs[mode].append(clone(predict(ex), 'cpu'))
                calls.append(list(banks[mode].calls))
            checks[mode] = [compare(x,y) for x,y in zip(outputs['native'], outputs[mode])]
            assert all(c['finite'] for c in checks[mode])
            banks[mode].allow_build = False
            if mode == 'kv':
                banks[mode].native.allow_build = False
            save(a.out/(mode+'_calls.json'), calls)
            save(a.out/'checks.json', checks)
            torch.save(outputs, a.out/'outputs.pt')
            print('READY', mode, sum(c['exact'] for c in checks[mode]), '/', frames, flush=True)
        if chunk is not None:chunk.allow_build=False
        costs['common_build_and_verification_ns'] = now_ns()-build_start
        save(a.out/'startup_costs.json', costs)
        for repeat in range(3):
            for mode in (list(banks) if repeat % 2 == 0 else list(reversed(banks))):
                activate(mode)
                measure(mode, repeat, predict)
        if chunk is not None:
            save(a.out/'chunk_calls.json',chunk.calls)
        if a.green_pair_bridge:
            from green_frame_pair import run
            run(model,examples,activate,predict,extract,pixels,vision,a.out,a.green_pair_bridge,
                original_forward if a.green_recapture else None,greedy if a.green_recapture else None,
                no_kv=a.description_full_no_kv,reverse=a.green_reverse)
        if a.profile_only:
            mode='no_kv' if a.description_full_no_kv else 'kv'
            activate(mode)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            with torch.cuda.nvtx.range('od_'+a.prompt+'_'+mode):
                value=predict(examples[0])
                torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            save(a.out/'profile_check.json',compare(outputs[mode][0],clone(value,'cpu')))
        if a.planner_confirm:
            from planner_v0_core import Candidate
            from planner_v1_core import select
            allowed = ['native']+[mode for mode in banks if all(c['exact'] for c in checks[mode])]
            candidates = [Candidate(mode, (int(mode!='native'),int(mode=='kv')),mode,True) for mode in allowed]
            def query(mode, repeat):
                assert repeat in (0,1)
                row = next(r for r in timings if r['mode']==mode and r['repeat']==repeat)
                return dict(value=float(np.median([f['wall_ms'] for f in row['frames']])),
                            measurement_s=sum(f['wall_ms'] for f in row['frames'])/1000)
            selected = select(candidates,'native',2*len(candidates),query,lambda c,s:None,2,seed=2711)
            save(a.out/'planner_selection.json',dict(selected,eligible=allowed,
                source='same-process development blocks 0/1; setup costs separately recorded'))
            if selected['selected'] in banks:
                activate(selected['selected'])
                measure(selected['selected'],3,predict)
                save(a.out/'planner_execution.json',dict(mode=selected['selected'],repeat=3,executed=True))
            else:
                save(a.out/'planner_execution.json',dict(mode='native',executed=False,
                    reason='native requires a fresh worker after in-place graph installation'))
        torch.save(outputs, a.out/'outputs.pt')
        save(a.out/'complete.json', dict(frames=frames, repeats=3, tf32=a.tf32, prompt=a.prompt,
            measured_outputs=sum(len(r['frames']) for r in timings), modes=['native']+list(banks),
            exact_to_native={k:sum(c['exact'] for c in v) for k,v in checks.items()},
            final_context=context(model), graph_shapes=[str(k) for k in
                (banks['kv'].graphs if 'kv' in banks else banks['no_kv'].packs)],
            qualification='finite development screen only; no driving qualification'))
        print('DEPLOYED_KV_COMPLETE', a.tf32, flush=True)


if __name__ == '__main__':
    main()
