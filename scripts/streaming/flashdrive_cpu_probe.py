"""Local video path cost; fetch/setup is separate from timed preparation."""
import argparse
import functools
import importlib
import io
import json
import os
from pathlib import Path
import time
import types
import zipfile

from flashdrive_candidate_probe import REVISION, fingerprints, import_official, save, sha


FEATURES = ['egomotion', 'camera_cross_left_120fov', 'camera_front_wide_120fov',
            'camera_cross_right_120fov', 'camera_front_tele_30fov']


def local_dataset(root):
    import pandas as pd
    from physical_ai_av.egomotion import EgomotionState
    from physical_ai_av.video import SeekVideoReader
    meta = json.loads((root/'complete.json').read_text())
    objects = {}
    for feature in FEATURES:
        files = meta['files'][feature]
        if feature == 'egomotion':
            df = pd.read_parquet(root/files['egomotion'])
            objects[feature] = EgomotionState.from_egomotion_df(df).create_interpolator(df['timestamp'].to_numpy(copy=True))
        else:
            objects[feature] = SeekVideoReader(io.BytesIO((root/files['video']).read_bytes()),
                pd.read_parquet(root/files['frame_timestamps'])['timestamp'].to_numpy(copy=True))
    features = types.SimpleNamespace(LABELS=types.SimpleNamespace(EGOMOTION='egomotion'),
        CAMERA=types.SimpleNamespace(**{f.upper():f for f in FEATURES[1:]}))
    return types.SimpleNamespace(features=features, get_clip_feature=lambda clip, feature, **kw:objects[feature]), objects


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--dataset-cache', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    import physical_ai_av
    official = import_official(a.source)
    manifest = json.loads((a.input_dir/'complete.json').read_text())
    split = json.loads(Path('findings/streaming/flashdrive_quality_split_20261027.json').read_text())
    assert manifest['entry'] in split['development']
    clip = manifest['entry']['clip_id']
    source = a.out/'local_clip'; source.mkdir()
    start = time.monotonic_ns()
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(revision=REVISION, cache_dir=str(a.dataset_cache))
    avdi.fs.open = functools.partial(avdi.fs.open, revision=REVISION)
    files = {}
    for feature in FEATURES:
        chunk_file = avdi.features.get_chunk_feature_filename(avdi.get_clip_chunk(clip), feature)
        entry_files = avdi.features.get_clip_files_in_zip(clip, feature)
        files[feature] = {}
        with avdi.open_file(chunk_file, maybe_stream=True) as handle, zipfile.ZipFile(handle) as archive:
            for role, path in entry_files.items():
                if role not in ('egomotion','video','frame_timestamps'):
                    continue
                assert archive.getinfo(path).file_size < 2**30
                name = feature+'_'+Path(path).name
                (source/name).write_bytes(archive.read(path))
                files[feature][role] = name
        print('LOCAL',feature,flush=True)
    save(source/'complete.json',dict(clip=clip,revision=REVISION,files=files,
        hashes={p.name:sha(p) for p in source.iterdir()},fetch_ns=time.monotonic_ns()-start))
    local, objects = local_dataset(source)
    cls = official.flashdrive.resolve_model_class('z-lab/Alpamayo-1.5-10B')
    config = cls.config_class.from_pretrained('z-lab/Alpamayo-1.5-10B')
    tokenizer = cls._build_tokenizer(None,config)
    helper = official.load_helper('z-lab/Alpamayo-1.5-10B')
    processor = helper.get_processor(tokenizer)
    loader = importlib.import_module('alpamayo1_5.load_physical_aiavdataset').load_physical_aiavdataset
    expected = json.loads((a.input_dir/'fingerprints.json').read_text())['streaming']
    decode_events = []
    for obj in objects.values():
        if hasattr(obj,'decode_images_from_timestamps'):
            original = obj.decode_images_from_timestamps
            def decode(*args,_original=original,**kwargs):
                t=time.monotonic_ns(); result=_original(*args,**kwargs)
                decode_events.append(time.monotonic_ns()-t)
                return result
            obj.decode_images_from_timestamps=decode
    rows=[]
    for i in range(24):
        decode_events.clear()
        t0=time.monotonic_ns()
        data=loader(clip,t0_us=1700000+i*100000,num_frames=4,avdi=local)
        t1=time.monotonic_ns()
        messages=helper.create_message(data['image_frames'].flatten(0,1),camera_indices=data['camera_indices'])
        t2=time.monotonic_ns()
        tokens=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,
            continue_final_message=True,return_dict=True,return_tensors='pt')
        t3=time.monotonic_ns()
        result=dict(tokenized_data=dict(tokens),**{k:data[k] for k in
            ('ego_history_xyz','ego_history_rot','ego_future_xyz','ego_future_rot')})
        if i:
            result=official.convert_to_streaming_window(result,*manifest['vision_token_ids'])
        t4=time.monotonic_ns()
        row=dict(index=i,source_time_us=1700000+i*100000,decode_ns=sum(decode_events),
            load_and_geometry_ns=t1-t0,message_ns=t2-t1,processor_ns=t3-t2,conversion_ns=t4-t3,
            full_prepare_ns=t4-t0,exact=fingerprints(result)==expected[i],
            absolute_camera_timestamps=data['absolute_timestamps'].tolist())
        rows.append(row);save(a.out/'rows.json',rows)
        print('CPU',i,round((t4-t0)/1e6,2),'exact',row['exact'],flush=True)
        assert row['exact'], 'Local preparation differs from frozen model input'
    save(a.out/'complete.json',dict(completed=True,threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),torch=torch.__version__,clip=clip,
        boundary='local compressed videos in memory through model inputs; includes log geometry and future truth work',
        setup_excluded=True,worker_sha256=sha(__file__),rows=len(rows)))


if __name__=='__main__':
    main()
