"""Read-only native MindDrive experiments, with process-local wrappers."""
import argparse
import json
from pathlib import Path
import time

import torch

from experiment_utils import clone, compare, describe, outputs, restore, save, sha256, state


def initialize(out, long_inputs=False):
    from adapters.minddrive.native import build_runtime, batch_for_index, sample_identity
    config = Path('/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py')
    checkpoint = Path('/opt/MindDrive/ckpts/minddrive_rltrain.pth')
    ann = Path('/opt/MindDrive/data/infos/b2d_infos_val.pkl' if long_inputs else
               '/opt/MindDrive/data/infos/b2d_infos_val_smoke8.pkl')
    runtime = build_runtime(config, checkpoint, ann, seed=0, workers_per_gpu=0)
    model = runtime.model.module
    model.save_path = str(out / 'native_text') + '/'
    for p in model.parameters():
        p.requires_grad_(False)
    prepared, refs, histories, preprocessing = [], [], [], []
    original = model.simple_test

    def capture(img_metas, **data):
        prepared.append((clone(img_metas), clone(data)))
        return original(img_metas, **data)

    model.simple_test = capture
    with torch.inference_mode():
        for i in range(min(66 if long_inputs else 8, len(runtime.dataset))):
            t = time.perf_counter()
            batch = batch_for_index(runtime, i)
            preprocessing.append((time.perf_counter()-t)*1000)
            result = runtime.model(batch, return_loss=False)
            torch.cuda.synchronize()
            refs.append(outputs(result))
            histories.append(state(model))
            print('native reference', i, flush=True)
    model.simple_test = original
    save(out / 'provenance.json', dict(
        files={str(p): sha256(p) for p in [config, checkpoint, ann, Path(__file__),
          Path('/opt/MindDrive/mmcv/models/detectors/minddrive.py')]},
        torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
        cpu_threads=torch.get_num_threads(), identities=[sample_identity(runtime,i) for i in range(len(prepared))],
        input_shapes=describe(prepared[2]), state_shapes=describe(histories[1]),
        preprocessing_ms=preprocessing, scope='native simple_test on prepared GPU inputs unless explicitly noted'))
    return runtime, model, prepared, refs, histories


def inventory(out, model, prepared, refs, histories):
    rows = []
    with torch.inference_mode():
        for repeat in range(3):
            restore(model, histories[1])
            for i in range(2, len(prepared)):
                metas, data = clone(prepared[i])
                torch.cuda.synchronize()
                begin = time.perf_counter()
                result = model.simple_test(metas, **data)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-begin)*1000
                row = dict(repeat=repeat,index=i,ms=elapsed,
                           output=compare(refs[i],outputs(result)),state=compare(histories[i],state(model)))
                rows.append(row)
                print('E0',repeat,i,round(elapsed,2),row['output']['exact'],row['state']['exact'],flush=True)
    save(out / 'e0.json', rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    runtime,model,prepared,refs,histories=initialize(args.out,long_inputs=args.mode in ('replay','mixed'))
    if args.mode == 'inventory':
        inventory(args.out,model,prepared,refs,histories)
    else:
        from minddrive_stages import run
        run(args.mode,args.out,runtime,model,prepared,refs,histories)
    print('COMPLETE',args.mode,flush=True)


if __name__=='__main__':
    main()
