"""Development VLM-only SafeAuto three-turn sequence, using scoped reuse.

Uses the existing paper_reconstructed RAG input contract. Does not run or
claim the repaired-release MLN/API decision path or real-time video service.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

from toolbox_registry import ScopedMemo
from prefix_kv_reuse import PrefixKVReuse


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--options', required=True)
    parser.add_argument('--seed', type=int, default=3010)
    parser.add_argument('--operator-variant', choices=['native','rms_compile','rms_gate_compile'])
    parser.add_argument('--profile-request', action='store_true')
    parser.add_argument('--nsys-request', action='store_true')
    parser.add_argument('--decode-execution', choices=['static','graph'])
    parser.add_argument('--decode-valid-length', action='store_true')
    parser.add_argument('--warm-all', action='store_true')
    parser.add_argument('--sm-pair-bridge', type=Path)
    parser.add_argument('--sm-membership-ptx', type=Path)
    parser.add_argument('--sm-reverse', action='store_true')
    parser.add_argument('--weight-quant', choices=['nf4','fp4'])
    parser.add_argument('--precompute-quant-scales', action='store_true')
    parser.add_argument('--bnb-stream-bridge', type=Path)
    parser.add_argument('--quant-keep-last', type=int,default=0)
    parser.add_argument('--fold-rms',action='store_true')
    parser.add_argument('--prefetch-ptx',type=Path)
    parser.add_argument('--prefetch-mode',choices=['serial','overlap'],default='overlap')
    parser.add_argument('--mlp-probe-library',type=Path)
    parser.add_argument('--tileops-rms-ptx', type=Path,
                        help='Optional verified TileOPs exported kernel, numeric candidate')
    parser.add_argument('--request-video', action='store_true',
                        help='Prepare video once per three-turn request, matching upstream evaluation')
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    opts = json.loads(args.options)
    assert set(opts).issubset({'preprocess_reuse', 'feature_reuse', 'prefix_kv'})
    assert 'feature_reuse' not in opts or 'preprocess_reuse' in opts or args.request_video
    assert not (args.request_video and 'preprocess_reuse' in opts)
    args.out.mkdir(parents=True, exist_ok=False)
    upstream = Path(spec['upstream'])
    os.chdir(upstream)
    sys.path.insert(0, str(upstream))
    import numpy as np
    import torch
    from torchvision.transforms import Compose
    from llava.constants import X_TOKEN_INDEX
    from llava.conversation import conv_templates, SeparatorStyle
    from llava.mm_utils import KeywordsStoppingCriteria, tokenizer_X_token, get_model_name_from_path
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init

    def fingerprint(tensor):
        value = tensor.detach().cpu().contiguous()
        return digest(value.numpy().tobytes())

    def rng_fingerprint():
        return dict(python=digest(repr(random.getstate()).encode()),
                    numpy=digest(repr(np.random.get_state()).encode()),
                    torch=fingerprint(torch.get_rng_state()), cuda=fingerprint(torch.cuda.get_rng_state()))

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    started = time.monotonic()
    disable_torch_init()
    tokenizer, model, processor, _ = load_pretrained_model(
        spec['model_path'], None, get_model_name_from_path(spec['model_path']), False, False, device='cuda')
    model.eval()
    if args.mlp_probe_library:
        from persistent_mlp_probe import run
        with torch.inference_mode():run(model.get_model().layers[0].mlp,args.mlp_probe_library,args.out)
        return
    if args.fold_rms:
        from fold_rms_weights import install
        with torch.inference_mode():save(args.out/'rms_fold.json',install(model.get_model().layers))
    if args.bnb_stream_bridge:
        from bnb_stream_bridge import install
        save(args.out/'bnb_stream_bridge.json',install(args.bnb_stream_bridge))
    if args.weight_quant:
        from weight_quant_tool import replace_linears
        save(args.out/'quantization.json', replace_linears(model.get_model().layers,args.weight_quant,args.quant_keep_last))
        torch.cuda.empty_cache()
    if args.precompute_quant_scales:
        assert args.weight_quant in ('nf4','fp4')
        from execution_tools import apply
        if args.weight_quant=='nf4':
            info=apply('quant_scale_precompute',model.get_model().layers,dict(immutable_weights=True,legacy_nf4_scales=True))
        else:
            from quant_scale_precompute import install
            info=install(model.get_model().layers)
        save(args.out/'quant_scale_precompute.json',info)
    if args.prefetch_ptx:
        from weight_prefetch import LayerPrefetch
        prefetch_owner=LayerPrefetch(model.get_model().layers,args.prefetch_ptx,args.prefetch_mode)
        save(args.out/'prefetch_identity.json',prefetch_owner.identity())
    save(args.out/'loaded_memory.json', dict(allocated_bytes=torch.cuda.memory_allocated(),
        reserved_bytes=torch.cuda.memory_reserved(), weight_quant=args.weight_quant))
    if args.operator_variant:
        from operator_tile_probe import install
        save(args.out/'operator_identity.json', install(model, args.operator_variant))
    if args.tileops_rms_ptx:
        assert not args.operator_variant
        from tileops_rms_runtime import install
        save(args.out/'operator_identity.json', install(model, args.tileops_rms_ptx))
    decoder_forward = model.get_model().forward
    static_decode = None
    if args.decode_execution:
        from static_decode_graph import StaticDecode
        static_decode = StaticDecode(model.get_model(), args.decode_execution=='graph',valid_length=args.decode_valid_length)
        decoder_forward = static_decode
    if args.sm_pair_bridge:
        assert static_decode is not None and args.decode_valid_length and args.sm_membership_ptx
        from safeauto_sm_pair import DecodeFixture
        sm_fixture=DecodeFixture(static_decode,model.lm_head)
        decoder_forward=sm_fixture
    if args.nsys_request:
        observed_forward = decoder_forward
        def decoder_forward(**kwargs):
            ids = kwargs.get('input_ids')
            label = 'od_decode' if ids is not None and ids.shape[1]==1 and kwargs.get('past_key_values') is not None else 'od_prefill'
            with torch.cuda.nvtx.range(label):
                return observed_forward(**kwargs)
    kv = PrefixKVReuse(decoder_forward, 'prefix_kv' in opts)
    model.get_model().forward = kv
    load_s = time.monotonic()-started
    video = processor['video']
    transforms = video.transform.transforms
    assert type(transforms[-1]).__name__ == 'RandomHorizontalFlipVideo'
    assert all(type(t).__name__ in ('Lambda','NormalizeVideo','ShortSideScale','CenterCropVideo') for t in transforms[:-1])
    backend = video.config.vision_config.video_decode_backend
    assert backend in ('decord', 'opencv'), backend
    prefix, tail = Compose(transforms[:-1]), transforms[-1]
    prep_cache, feature_cache = ScopedMemo(), ScopedMemo()
    original_encode = model.encode_videos
    current_pixel_key = None
    feature_audit = []
    auditing = False

    def prepare(frame):
        tensors = []
        for relative in frame['video']:
            path = str(upstream/relative)
            if 'preprocess_reuse' in opts:
                prepared = prep_cache.get(path, lambda path=path: video.image_processor(
                    path, prefix, video_decode_backend=backend, num_frames=video.config.vision_config.num_frames))
                pixel = tail(prepared).unsqueeze(0)
            else:
                pixel = video(path, return_tensors='pt')['pixel_values']
            tensors.append(pixel)
        key = tuple(fingerprint(t) for t in tensors)
        images = [[[t.to(model.device, dtype=torch.float16) for t in tensors]], ['video']]
        return images, key

    def encode(videos):
        def compute():
            before = rng_fingerprint() if auditing else None
            value = original_encode(videos)
            if auditing:
                after = rng_fingerprint()
                assert before == after, 'video encoder consumed RNG'
                feature_audit.append(dict(rng_unchanged=True, feature_sha256=fingerprint(value)))
            return value
        if 'feature_reuse' in opts:
            return feature_cache.get(current_pixel_key, compute)
        return compute()
    model.encode_videos = encode
    rows = {str(r['id']):r for r in json.loads(Path(spec['conversation']).read_text())}
    identity = dict(torch=torch.__version__, options=opts, upstream_commit=spec['upstream_commit'],
        model_path=spec['model_path'], model_config_sha256=digest((Path(spec['model_path'])/'config.json').read_bytes()),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        video_backend=backend, transform_types=[type(t).__name__ for t in transforms],
        video_preparation_scope='request' if args.request_video else 'turn_legacy',
        scope='paper_reconstructed three-turn VLM with fixed retrieved context; no MLN/API',
        load_s=load_s, spec_sha256=digest(args.spec.read_bytes()))
    save(args.out/'identity.json', identity)
    records = []
    native_buffers = {k:v.detach().cpu().clone() for k,v in model.get_video_tower().named_buffers()}
    # Two warm/audit requests, then all clips twice. Same per-clip RNG for paired processes.
    schedule = [('audit', -1, spec['sample_ids'][0]), ('warmup', -1, spec['sample_ids'][0])]
    if args.warm_all:
        schedule += [('warmup', -2, sid) for sid in spec['sample_ids']]
    schedule += [('measure', repeat, sid) for repeat in range(2) for sid in spec['sample_ids']]
    if args.profile_request:
        schedule += [('profile', -1, spec['sample_ids'][0])]
    if args.nsys_request:
        schedule += [('nsys', -1, spec['sample_ids'][0])]
    with torch.inference_mode():
        for phase, repeat, sid in schedule:
            if phase == 'nsys':
                torch.cuda.cudart().cudaProfilerStart()
            auditing = phase == 'audit'
            frame = rows[str(sid)]
            seed = args.seed+int(sid)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            prep_cache.begin((phase, repeat, sid)); feature_cache.begin((phase, repeat, sid))
            kv.begin()
            conv = conv_templates['driving'].copy()
            answers, tokens, pixels, parts = [], [], [], []
            before_rng = rng_fingerprint()
            captures_before = static_decode.stats['captures'] if static_decode else 0
            torch.cuda.synchronize(); start = time.monotonic_ns()
            request_preparation_ms = 0.
            prepare_calls = 0
            if args.request_video:
                images, current_pixel_key = prepare(frame)
                prepare_calls += len(frame['video'])
                torch.cuda.synchronize()
                request_preparation_ms = (time.monotonic_ns()-start)/1e6
                expected = random.Random(seed)
                for _ in frame['video']:
                    expected.random()
                assert random.getstate() == expected.getstate(), 'unexpected request preprocessing RNG'
            profile = nullcontext()
            if phase == 'profile':
                from operator_tile_probe import ProfileRequest
                profile = ProfileRequest(model, args.out)
            profile.__enter__()
            for qi in (0,2,4):
                part_start = time.monotonic_ns()
                conv.append_message(conv.roles[0], frame['conversations'][qi]['value'])
                conv.append_message(conv.roles[1], None)
                input_ids = tokenizer_X_token(conv.get_prompt(), tokenizer, X_TOKEN_INDEX['VIDEO'], return_tensors='pt').unsqueeze(0).cuda()
                if not args.request_video:
                    images, current_pixel_key = prepare(frame)
                    prepare_calls += len(frame['video'])
                pixels.append(current_pixel_key)
                prep_end = time.monotonic_ns()
                stop = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
                kv_start = len(kv.calls)
                output_ids = model.generate(input_ids, images=images, do_sample=False, temperature=0.,
                    max_new_tokens=512, use_cache=True,
                    stopping_criteria=[KeywordsStoppingCriteria([stop], tokenizer, input_ids)])
                answer = tokenizer.decode(output_ids[0,input_ids.shape[1]:]).strip().replace('</s>','')
                conv.messages[-1][-1] = answer
                torch.cuda.synchronize()
                parts.append(dict(preparation_ms=(prep_end-part_start)/1e6,
                    generation_ms=(time.monotonic_ns()-prep_end)/1e6,
                    input_tokens=input_ids.shape[1], decoder=kv.statistics(kv_start)))
                answers.append(answer)
                tokens.append(output_ids[0,input_ids.shape[1]:].tolist())
            profile.__exit__(None, None, None)
            wall_ms = (time.monotonic_ns()-start)/1e6
            after_rng = rng_fingerprint()
            if auditing:
                assert all(torch.equal(native_buffers[k], v.detach().cpu()) for k,v in model.get_video_tower().named_buffers()), 'encoder state changed'
            row = dict(phase=phase, repeat=repeat, sample_id=sid, wall_ms=wall_ms, parts=parts,
                request_preparation_ms=request_preparation_ms, video_prepare_calls=prepare_calls,
                answers=answers, tokens=tokens, pixels=pixels, rng_before=before_rng, rng_after=after_rng,
                preparation_hits=prep_cache.hits, feature_hits=feature_cache.hits)
            row['graph_captures']=(static_decode.stats['captures'] if static_decode else 0)-captures_before
            if phase=='measure' and args.warm_all:
                assert row['graph_captures']==0, 'capture cost entered warmed timing'
            records.append(row);save(args.out/'records.json', records)
            print('FRAME', phase, repeat, sid, round(wall_ms,2), prep_cache.hits, feature_cache.hits, flush=True)
            if args.sm_pair_bridge:
                following,_=prepare(rows[str(spec['sample_ids'][1])])
                vision_pixels=torch.stack(following[0][0],dim=0).view(-1,3,8,224,224)
                sm_fixture.probe(original_encode,vision_pixels,args.out/'sm_pair',args.sm_pair_bridge,
                                 args.sm_membership_ptx,args.sm_reverse)
                save(args.out/'complete.json',dict(scope='SM stage-pair only',current_sample=sid,next_sample=spec['sample_ids'][1]))
                return
            if phase == 'nsys':
                torch.cuda.cudart().cudaProfilerStop()
    if static_decode:
        save(args.out/'static_decode.json', static_decode.stats)
    save(args.out/'feature_audit.json', feature_audit)
    save(args.out/'complete.json', dict(measured=sum(r['phase']=='measure' for r in records), sample_ids=spec['sample_ids'],
        options=opts, peak_cuda_bytes=torch.cuda.max_memory_allocated(), load_s=load_s))


if __name__ == '__main__':
    main()
