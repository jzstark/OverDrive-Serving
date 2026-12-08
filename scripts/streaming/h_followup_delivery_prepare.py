"""Registered CPU-only final-family preparation for confirmation and census.

This hook never reads reserved model outputs or launches an experiment worker.
Search terminals and explicit exclusions fix the family before confirmation.
"""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

from g3_resume_search import read,save,sha
from h4_census_campaign import freeze_family
from h_followup_supervisor import freeze as freeze_queue, verify as verify_queue


def validate_config(config):
    members=config['members'];names=[m['name'] for m in members]
    if len(members)!=10 or len(set(names))!=10:raise ValueError('exactly ten uniquely named predeclared family members required')
    if any(not name.replace('_','').replace('-','').isalnum() for name in names):raise ValueError('invalid family member name')
    auth=config['authorization']
    if auth.get('approved') is not True or not auth.get('authority'):raise ValueError('registered continuing execution authority required')


def terminal_member(member,family_root):
    path=Path(member['result']).resolve();sources={}
    result=read(path) if path.exists() else None
    if result is not None:sources[str(path)]=sha(path)
    if result is None or result.get('status') not in ('complete','blocked'):
        queue=Path(member['queue_finished']).resolve() if member.get('queue_finished') else None
        queue_result=read(queue) if queue and queue.exists() else {}
        entry=queue_result.get('tasks',{}).get(member.get('task_id'))
        blocked=family_root/'blocked'/f'{member["name"]}.json'
        if entry and entry.get('status')=='blocked':
            sources[str(queue)]=sha(queue)
            result=dict(status='blocked',reason=entry.get('reason','queue task blocked'),
                source_queue=str(queue),source_queue_sha256=sha(queue),task_id=member['task_id'],
                queue_task=entry,original_result=str(path),original_result_sha256=sources.get(str(path)))
            save(blocked,result)
        else:
            chain=Path(member['chain_state']).resolve() if member.get('chain_state') else None
            stage_id=member.get('stage_id')
            if blocked.exists() and read(blocked).get('source_chain_state')==str(chain):
                result=read(blocked)
                if result.get('status')!='blocked' or result.get('stage_id')!=stage_id:
                    raise ValueError('blocked chain snapshot identity mismatch')
            else:
                if chain is None or not chain.exists():raise ValueError('family member is not terminal: '+member['name'])
                raw=chain.read_bytes();state=json.loads(raw)
                stage=state.get('blocked',{}).get(stage_id) or state.get('stages',{}).get(stage_id)
                if not isinstance(stage,dict) or stage.get('status')!='blocked':
                    raise ValueError('chain does not establish member terminal: '+member['name'])
                result=dict(status='blocked',reason=stage.get('reason','chain stage blocked'),stage_id=stage_id,
                    source_chain_state=str(chain),source_chain_state_sha256=hashlib.sha256(raw).hexdigest(),
                    source_chain_epoch=state.get('heartbeat_epoch'),chain_state_snapshot=state,
                    original_result=str(path),original_result_sha256=sources.get(str(path)))
                save(blocked,result)
        path=blocked;sources[str(path)]=sha(path)
    row=result.get('selected')
    include=result['status']=='complete' and isinstance(row,dict) and row.get('qualified') is True and isinstance(row.get('candidate'),dict)
    reason=None if include else ('terminal blocked: '+str(result.get('stop_reason') or result.get('reason') or result.get('error') or 'see preserved source')
        if result['status']=='blocked' else 'completed search produced no qualified automatic selection')
    return dict(name=member['name'],result=str(path),include=include,reason=reason),sources


def fixed_family(config,config_path):
    root=Path(config['family_root']).resolve();root.mkdir(parents=True,exist_ok=True)
    path=root/'family.json';seal=root/'family_seal.json'
    if seal.exists():
        frozen=read(seal)
        if frozen['config_sha256']!=sha(config_path):raise ValueError('family configuration changed after registration')
        for source,expected in frozen['source_sha256'].items():
            if sha(source)!=expected:raise ValueError('frozen family source changed: '+source)
        freeze_family(read(path));return path
    members=[];sources={}
    # No partial family is handed to a downstream prepare call.
    for member in config['members']:
        entry,used=terminal_member(member,root);members.append(entry);sources.update(used)
    declaration=dict(required_members=[m['name'] for m in config['members']],members=members)
    freeze_family(declaration)
    save(path,declaration);sources[str(path)]=sha(path)
    save(seal,dict(config_sha256=sha(config_path),source_sha256=sources,registered_epoch=time.time()))
    return path


def verify_task(out):
    frozen=read(out/'frozen.json')
    for path,expected in frozen['source_sha256'].items():
        if sha(path)!=expected:raise ValueError('prepared task source changed: '+path)
    return frozen


def archive_partial(path):
    if not path.exists():return None
    if (path/'paid.json').exists() or (path/'finished.json').exists():raise ValueError('unfrozen directory already has execution evidence: '+str(path))
    archived=path.with_name(path.name+f'.staging-{time.time_ns()}');path.rename(archived)
    save(archived/'abandoned_preparation.json',dict(original_path=str(path),preserved_epoch=time.time(),reason='incomplete CPU prepare; no frozen identity'))
    return str(archived)


def authorize(out,authority):
    expected=dict(approved=True,freeze_sha256=sha(out/'frozen.json'),authority=authority)
    path=out/'authorization.json'
    if path.exists():
        old=read(path)
        if old.get('approved') is not True or old.get('freeze_sha256')!=expected['freeze_sha256']:
            raise ValueError('existing authorization does not match prepared identity')
    else:save(path,expected)


def hook_costs(receipts):
    total=0.
    for path in receipts:
        row=read(path);attempt=row.get('chain_prepare_attempt')
        wrapper=Path(attempt)/'result.json' if attempt else None
        if wrapper is not None and wrapper.exists():
            cost=read(wrapper).get('wall_s')
        else:cost=row.get('wall_s')
        if cost is None:raise ValueError('unfinished CPU preparation has no exact wall receipt: '+str(path))
        if not isinstance(cost,(int,float)) or not math.isfinite(cost) or cost<0:raise ValueError('invalid CPU preparation fee: '+str(path))
        total+=cost
    return total


def preparation_extra(frozen):
    """Closing hook/wrapper overhead, available before the GPU task starts."""
    directory=frozen.get('prepare_hook_receipts')
    if not directory:return 0.
    return max(0.,hook_costs(sorted(Path(directory).glob('[0-9][0-9][0-9][0-9].json')))-frozen['prepare_s'])


def prepare_action(config_path,action):
    began=time.monotonic();config=read(config_path);validate_config(config)
    root=Path(config['family_root']).resolve();root.mkdir(parents=True,exist_ok=True)
    lock=os.open(root/'prepare.lock',os.O_CREAT|os.O_RDWR,0o600);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    attempts=root/'hooks'/action;attempts.mkdir(parents=True,exist_ok=True)
    history=sorted(attempts.glob('[0-9][0-9][0-9][0-9].json'))
    receipt=attempts/f'{len(history)+1:04d}.json'
    try:old_cost=hook_costs(history)
    except Exception:
        os.close(lock);raise
    chain_attempt=os.environ.get('H_CHAIN_PREPARE_ATTEMPT_DIR')
    save(receipt,dict(status='running',started_epoch=time.time(),config_sha256=sha(config_path),chain_prepare_attempt=chain_attempt))
    result={};out=Path(config[action+'_out']).resolve();queue=Path(config[action+'_queue']).resolve()
    try:
        family=fixed_family(config,config_path)
        if action=='census':
            prior=Path(config['confirmation_out']).resolve()/'finished.json'
            if not prior.exists() or read(prior).get('status')!='complete':raise ValueError('independent confirmation is not complete')
        fresh=not (out/'frozen.json').exists()
        if fresh:
            archived=archive_partial(out)
            if action=='confirmation':
                from h_followup_confirmation import prepare
                prepare(out,family=family,campaign=Path(config['campaign']),protocol=Path(config['confirmation_protocol']),runtime_manifest=Path(config['runtime_manifest']))
            else:
                from h4_census_campaign import prepare
                prepare(out,family=family,spec=Path(config['census_spec']),pool=Path(config['pool']),audit=Path(config['audit']),
                    campaign=Path(config['campaign']),protocol=Path(config['census_protocol']),prior_confirmation=prior,runtime_manifest=Path(config['runtime_manifest']))
            result['preserved_partial']=archived
        frozen=verify_task(out)
        if not (out/'authorization.json').exists():
            # All prior failed CPU preparations stay charged after staging recovery.
            # Queue publication tail is separately retained in this hook receipt.
            frozen['prepare_s']=max(frozen.get('prepare_s',0.),old_cost+time.monotonic()-began)
            frozen['prepare_hook_receipts']=str(attempts)
            save(out/'frozen.json',frozen)
            save(out/'state.json',dict(status='prepared',cost_s=frozen.get('prior_confirmation_cost_s',0.)+frozen['prepare_s'],
                completed_ids=[],query_count=0,workers=[],heartbeat_epoch=time.time()))
        authorize(out,config['authorization']['authority'])
        if not (queue/'frozen.json').exists():
            result['preserved_partial_queue']=archive_partial(queue)
            inherited=frozen.get('prior_confirmation_cost_s',0.)
            remaining=8*3600-inherited-frozen['prepare_s']
            if remaining<=0:raise ValueError('shared eight-hour budget exhausted during CPU preparation')
            runner='h_followup_confirmation.py' if action=='confirmation' else 'h4_census_campaign.py'
            task=dict(id='final_'+action,argv=[config['python'],str(out/'controller'/runner),'run','--out',str(out)],
                cwd=str(Path(config.get('cwd',Path(__file__).resolve().parents[2])).resolve()),root=str(out),terminal=str(out/'finished.json'),
                timeout_s=remaining+60,max_attempts=3,reserve_bytes=25*2**30,estimated_growth_bytes=2*2**30,
                cost_group='safeauto_final_delivery',source_sha256={str(out/'frozen.json'):sha(out/'frozen.json')})
            declaration=deepcopy(config['queue_defaults']);declaration['tasks']=[task]
            queue_input=root/f'{action}_queue.json';save(queue_input,declaration);freeze_queue(queue_input,queue)
        authorize(queue,config['authorization']['authority']);verify_queue(queue)
        result.update(status='complete',queue=str(queue),task=str(out),family=str(family),
            task_freeze_sha256=sha(out/'frozen.json'),queue_freeze_sha256=sha(queue/'frozen.json'),
            charged_prepare_s=frozen['prepare_s'])
        return result
    except Exception as error:
        result.update(status='failed',reason=f'{type(error).__name__}: {error}');raise
    finally:
        result.update(wall_s=time.monotonic()-began,finished_epoch=time.time(),prior_hook_wall_s=old_cost,chain_prepare_attempt=chain_attempt)
        if 'charged_prepare_s' in result:result['publication_or_revalidation_s']=max(0.,old_cost+result['wall_s']-result['charged_prepare_s'])
        save(receipt,result);os.close(lock)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--action',choices=('confirmation','census'),required=True);args=parser.parse_args()
    prepare_action(args.config.resolve(),args.action)
