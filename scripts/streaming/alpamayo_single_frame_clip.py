"""Materialize only the decoded windows needed for the independent clip replication."""
import argparse
import functools
import json
from pathlib import Path
import zipfile

from alpamayo_single_frame_search import OUT, ROOT, save
from flashdrive_cpu_probe import FEATURES, local_dataset
from flashdrive_candidate_probe import REVISION, sha

CLIP = 'e807dad0-2092-48ec-955b-6a0cf5ae9392'


def main():
    import torch
    import physical_ai_av
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', action='store_true')
    primary = parser.parse_args().primary
    clip = '888196c0-4a08-4097-a7d1-de94bfe84fa9' if primary else CLIP
    folder = ROOT / 'inputs/alpamayo-primary' if primary else OUT / 'second_clip'
    folder.mkdir(parents=True, exist_ok=True)
    cache = ROOT / 'runs/streaming/flashdrive_official_smoke_20261027/dataset_cache'
    if not (folder/'complete.json').exists():
        ds = physical_ai_av.PhysicalAIAVDatasetInterface(revision=REVISION, cache_dir=str(cache))
        ds.fs.open = functools.partial(ds.fs.open, revision=REVISION)
        files = {}
        for key in FEATURES:
            archive_path = ds.features.get_chunk_feature_filename(ds.get_clip_chunk(clip), key)
            files[key] = {}
            with ds.open_file(archive_path, maybe_stream=True) as handle, zipfile.ZipFile(handle) as archive:
                for role, name in ds.features.get_clip_files_in_zip(clip, key).items():
                    if role not in ('egomotion','video','frame_timestamps'):
                        continue
                    dest = folder / (key+'_'+Path(name).name)
                    assert archive.getinfo(name).file_size < 2**30
                    dest.write_bytes(archive.read(name))
                    files[key][role] = dest.name
            print('Downloaded', key, flush=True)
        save(folder/'complete.json', dict(clip=clip, revision=REVISION, files=files))
    local, _ = local_dataset(folder)
    frames, windows = {}, []
    torch.set_num_threads(4)
    for i in range(184 if primary else 37):
        data = load_physical_aiavdataset(clip, t0_us=1700000+100000*i, num_frames=4, avdi=local)
        keys = []
        for camera, images, times in zip(data['camera_indices'], data['image_frames'], data['absolute_timestamps']):
            group = []
            for image, time in zip(images, times):
                key = f'{int(camera)}:{int(time)}'
                if key not in frames:
                    frames[key] = image.clone()
                group.append(key)
            keys.append(group)
        windows.append(dict(frame_keys=keys, **{k:data[k] for k in ('camera_indices','ego_history_xyz',
                            'ego_history_rot','ego_future_xyz','ego_future_rot')}))
    torch.save(dict(frames=frames,windows=windows), folder/'raw.pt')
    pack = dict(clip=clip, windows=len(windows), sha256=sha(folder/'raw.pt'))
    save(folder/'raw_identity.json', pack)
    metadata = json.loads((folder/'complete.json').read_text())
    save(folder/'complete.json', dict(metadata, **pack))


if __name__ == '__main__':
    main()
