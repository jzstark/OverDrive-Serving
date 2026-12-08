"""Finish the registered LGP confirmation queue, then release the GPU to E1."""
import argparse
import json
from pathlib import Path
import time

from toolbox_supervisor import run, save


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    while not (root/'rest_supervisor/finished.json').exists() or (root/'rest_supervisor/active.json').exists():
        save(root/'confirmation_waiting.json',dict(heartbeat_epoch=time.time(),waiting_for='rest_supervisor'))
        time.sleep(5)
    rest=json.loads((root/'rest_supervisor/finished.json').read_text())
    if not rest['all_ok']:
        save(root/'confirmation_stopped.json',dict(reason='profile queue incomplete; inspect before release'))
        return
    spent=sum(row['wall_s'] for phase in ('pilot','rest')
              for row in json.loads((root/(phase+'_supervisor/progress.json')).read_text()))
    remaining=14400-spent
    jobs=json.loads((root/'all_confirmation_jobs.json').read_text())
    if remaining < sum(job['timeout_s'] for job in jobs):
        save(root/'confirmation_stopped.json',dict(reason='insufficient registered worst-case budget',remaining_s=remaining))
        return
    for previous,job in zip(jobs,jobs[1:]):job['needs']=[previous['name']]
    run(jobs,root/'confirmation_supervisor',remaining)
    outcome=json.loads((root/'confirmation_supervisor/finished.json').read_text())
    if any(row['status']=='timeout' for row in outcome['records']):
        save(root/'confirmation_stopped.json',dict(reason='timeout requires process cleanup check'))
        return
    save(root/'gpu_released.json',dict(epoch=time.time(),confirmation_all_ok=outcome['all_ok'],
        total_paid_s=spent+sum(row['wall_s'] for row in outcome['records']),
        next_experiment='MindDrive E1; require no compute processes before launch'))
    (root/'confirmation_waiting.json').unlink(missing_ok=True)


if __name__=='__main__':main()
