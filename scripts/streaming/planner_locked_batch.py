"""Bounded locked-artifact repeats; source snapshot includes uncommitted edits."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

from search_space_batch import ROOT, RESULTS, minddrive_command, save, snapshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--settings-file', type=Path)
    p.add_argument('--cold', action='store_true')
    p.add_argument('--cache-seed', default='minddrive_period_matrix_20261027b_0')
    p.add_argument('--torch-threads', type=int, default=24)
    p.add_argument('--interop-threads', type=int, default=24)
    p.add_argument('--opencv-threads', type=int, default=32)
    a = p.parse_args()
    assert a.name.replace('_', '').isalnum()
    assert shutil.disk_usage(ROOT).free >= 25*2**30
    campaign = RESULTS/a.name
    campaign.mkdir(exist_ok=False)
    source = snapshot(campaign/'source')
    name = a.name+'_md'
    command = minddrive_command(source, name, 'autocast', 2711)
    command = [s.replace('minddrive_service_capture_v1', 'minddrive_20hz_capture_v1') for s in command]
    entry = command.index('/opt/OverDrive_src/scripts/streaming/minddrive_service_pair.py')
    command = command[:entry]+['/opt/OverDrive_src/scripts/streaming/minddrive_period_probe.py',
        '--capture', '/results/minddrive_20hz_capture_v1', '--out', '/results/'+name,
        '--frames', '200', '--seed', '2711',
        '--torch-threads',str(a.torch_threads),'--interop-threads',str(a.interop_threads),
        '--opencv-threads',str(a.opencv_threads)]
    if not a.cold:
        assert a.cache_seed.replace('_', '').isalnum()
        command += ['--cache-seed', '/results/'+a.cache_seed+'/inductor_cache']
    if a.settings_file:
        settings = json.loads(a.settings_file.read_text())
        save(campaign/'selected_settings.json', settings)
        command += ['--settings-file','/results/'+a.name+'/selected_settings.json']
    else:
        command += ['--locked-repeats','3']
    save(campaign/'command.json', command)
    save(campaign/'container.json', json.loads(subprocess.check_output(
        ['docker', 'image', 'inspect', 'overdrive-minddrive-closedloop:20261020-deps'], text=True)))
    start = time.monotonic_ns()
    with (campaign/'minddrive.log').open('w') as log:
        try:
            result = subprocess.run(command, cwd=source, stdout=log, stderr=log, timeout=2400)
            code = result.returncode
        except subprocess.TimeoutExpired:
            subprocess.run(['docker', 'stop', '-t', '10', 'overdrive-search-'+name], stdout=log, stderr=log)
            code = 124
    save(campaign/'finished.json', dict(returncode=code,wall_ns=time.monotonic_ns()-start))
    print('LOCKED_BATCH', name, 'exit', code, flush=True)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
