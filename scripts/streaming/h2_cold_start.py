"""CPU state machine for fresh H2 conditional sensitivity acquisition.

The runner owns frozen identities, native output paths, process receipts and
wall-clock budgets. This module reads no prior campaign or performance table.
"""
from copy import deepcopy
import math
from pathlib import Path
import random

from g0_full_space import domains, identity, native_start
from g2_sensitivity_pilot import correct_parent_drift, make_observation
from g2_sensitivity_v3 import receipt as validate_delivery_receipt


def outer_controls(layers=32):
    result = []
    for feature in (0, 1):
        for prefix in (0, 1):
            for execution in (None, 'graph'):
                parameters = {key:values[0] for key,values in domains(layers)['layerwise'].items()}
                parameters.update(feature=feature, prefix=prefix, decode=execution, scales=1)
                result.append(dict(name=f'control_f{feature}_p{prefix}_{execution or "eager"}',
                    candidate=dict(family='layerwise', parameters=parameters), role='control'))
    return result


def intervention_jobs(parent, seed, layers=32):
    children = []
    for layer in range(layers):
        for precision in ('nf4', 'fp4'):
            candidate = deepcopy(parent)
            candidate['parameters'][f'L{layer}'] = precision
            children.append(dict(name=f'layer_{layer:02}_{precision}', candidate=candidate,
                role='intervention', parent_id='parent', parent_candidate_key=identity(parent),
                layer=layer, precision=precision))
    random.Random(seed).shuffle(children)
    jobs = []
    for index, child in enumerate(children, 1):
        jobs.append(child)
        if index % 16 == 0:
            jobs.append(dict(name=f'parent_after_{index}', candidate=deepcopy(parent), role='parent_refresh'))
    return jobs


def observation_for(job, oracle_row, *, context, midpoint_epoch, records=None,
                    repeated=None, native_records=None, parent_records=None):
    """Convert one real oracle receipt using the unchanged G2 quality contract.

    Failed candidates have no fabricated cost/quality cell. Their actual process
    fee and output path remain available. Native replay and parent gates are
    enforced by accept(), independently of normal candidate quality failures.
    """
    if oracle_row['candidate'] != job['candidate']:
        raise ValueError('oracle candidate differs from pending acquisition job')
    if oracle_row['status'] == 'ok':
        if records is None or repeated is None:
            raise ValueError('successful oracle needs complete ledger and self-replay results')
        if job['role'] != 'native':
            validate_delivery_receipt(Path(oracle_row['output']), job, records)
        reference = records if job['role']=='native' else native_records
        if reference is None:
            raise ValueError('new native ledger required before candidate assessment')
        row = make_observation(job, records, repeated, reference, parent_records,
                               oracle_row['cost_s'], deepcopy(context))
    else:
        row = dict(observation_id=job['name'], candidate=deepcopy(job['candidate']),
            status=oracle_row['status'], qualified=False, loss=None, event_sample_ids=None,
            cost_s=oracle_row['cost_s'], context=deepcopy(context))
        for key in ('parent_id', 'parent_candidate_key', 'layer', 'precision'):
            if key in job:
                row[key] = job[key]
    row.update(output=oracle_row.get('output'), measurement_midpoint_epoch=midpoint_epoch,
               oracle_receipt=deepcopy(oracle_row), role=job['role'])
    return row


class ColdStartAcquisition:
    """native + seven controls + parent + 64 interventions + four refreshes.

    The freshly executed legacy native supplies the 00/eager control. If this
    control wins, the selected layerwise parent is still separately materialized
    and checked. Thus all 77 observations are new, with no inherited failure.
    """
    def __init__(self, *, seed, context, layers=32, query_budget=200,
                 cost_budget_s=14*3600., preparation_cost_s=0.):
        if not 1 <= layers <= 32:
            raise ValueError('one to 32 layers required')
        if not math.isfinite(cost_budget_s) or cost_budget_s<=0:
            raise ValueError('positive finite cost budget required')
        if not math.isfinite(preparation_cost_s) or preparation_cost_s<0:
            raise ValueError('invalid preparation cost')
        required={'source_identity','sample_ids','contract_identity','task_identity'}
        if not required<=set(context) or not context['sample_ids']:
            raise ValueError('complete fresh measurement context required')
        expected=9+2*layers+(2*layers)//16
        if query_budget<expected:
            raise ValueError('query budget cannot fit full cold acquisition')
        self.seed=seed;self.context=deepcopy(context);self.layers=layers
        self.query_budget=query_budget;self.cost_budget_s=cost_budget_s
        self.preparation_cost_s=preparation_cost_s
        self.carried_overhead_s=0.
        self.observations=[];self.pending=None;self.selection=None
        self.status='running';self.stop_reason=None

    @property
    def paid_s(self):
        return self.preparation_cost_s+self.carried_overhead_s+sum(row['cost_s'] for row in self.observations)

    @property
    def expected_observations(self):
        return 9+2*self.layers+(2*self.layers)//16

    def advance(self, remaining_s=None):
        """Return the same pending job until its real observation is accepted."""
        if self.status!='running':
            return None
        if self.pending is not None:
            return deepcopy(self.pending)
        if self.paid_s>=self.cost_budget_s or (remaining_s is not None and remaining_s<=0):
            self.status='stopped';self.stop_reason='cost_budget';return None
        count=len(self.observations)
        controls=outer_controls(self.layers)
        if count==0:
            job=dict(name='native',candidate=native_start(self.layers),role='native',
                     control_name=controls[0]['name'])
        elif count<8:
            job=deepcopy(controls[count])
        elif count==8:
            order={job['name']:index for index,job in enumerate(controls)}
            good=[row for row in self.observations
                  if row['status']=='complete' and row['qualified'] and row.get('control_name') in order]
            if not good:
                self.status='blocked';self.stop_reason='no_qualified_control';return None
            selected=min(good,key=lambda row:(row['loss'],order[row['control_name']]))
            candidate=controls[order[selected['control_name']]]['candidate']
            self.selection=dict(selected_observation_id=selected['observation_id'],
                control_name=selected['control_name'],candidate=deepcopy(candidate),loss=selected['loss'],
                selected_parent_id='parent',parent_confirmation_status='pending',
                control_observations=[row['observation_id'] for row in self.observations])
            job=dict(name='parent',candidate=deepcopy(candidate),role='parent')
        else:
            future=intervention_jobs(self.selection['candidate'],self.seed,self.layers)
            if count-9==len(future):
                self.status='complete';return None
            job=future[count-9]
        self.pending=deepcopy(job)
        return deepcopy(job)

    def accept(self, job, observation):
        if self.pending is None or job!=self.pending:
            raise ValueError('observation does not match pending acquisition job')
        row=deepcopy(observation)
        if row['observation_id']!=job['name'] or row['candidate']!=job['candidate']:
            raise ValueError('acquisition observation identity mismatch')
        if row['context']!=self.context:
            raise ValueError('acquisition observation belongs to another task')
        if any(row['observation_id']==old['observation_id'] for old in self.observations):
            raise ValueError('duplicate acquisition observation')
        if not math.isfinite(row['cost_s']) or row['cost_s']<0:
            raise ValueError('invalid actual process fee')
        if not math.isfinite(row['measurement_midpoint_epoch']):
            raise ValueError('measurement timestamp required')
        if row['qualified'] and (row['status']!='complete' or row['loss'] is None):
            raise ValueError('qualified acquisition needs complete measurement')
        row['role']=job['role']
        for key in ('parent_id','parent_candidate_key','layer','precision'):
            if key in job:
                if key in row and row[key]!=job[key]:
                    raise ValueError('intervention provenance mismatch')
                row[key]=job[key]
        if job['role'] in ('native','control'):
            row['control_name']=job.get('control_name',job['name'])
        parents=[r['observation_id'] for r in self.observations if r['role'] in ('parent','parent_refresh')]
        row['paired_parent_observation_id']=parents[-1] if parents else None
        row['additional_parent_refs']=parents[1:]
        self.observations.append(row);self.pending=None
        if row['status']=='infrastructure_failure':
            self.status='blocked';self.stop_reason='infrastructure_failure'
        elif job['role']=='native' and (not row['qualified'] or not row.get('self_replay')
                                       or set(row['self_replay'])!=set(self.context['sample_ids'])
                                       or not all(row['self_replay'].values())):
            self.status='blocked';self.stop_reason='native_gate_failed'
        elif job['role'] in ('parent','parent_refresh') and not row['qualified']:
            self.status='blocked';self.stop_reason='selected_or_refreshed_parent_gate_failed'
        elif job['role']=='parent':
            self.selection['parent_confirmation_status']='qualified'
        if self.paid_s>self.cost_budget_s:
            self.status='stopped';self.stop_reason='cost_budget'

    def receipt(self, total_cost_s=None):
        total=self.paid_s if total_cost_s is None else total_cost_s
        if not math.isfinite(total) or total+1e-8<self.paid_s:
            raise ValueError('total cost omits new paid acquisition')
        corrections=correct_parent_drift(self.observations)
        return dict(schema='h2_fresh_acquisition_v1',seed=self.seed,context=deepcopy(self.context),layers=self.layers,
            query_budget=self.query_budget,cost_budget_s=self.cost_budget_s,
            preparation_cost_s=self.preparation_cost_s,total_cost_s=total,wall_s=total,
            process_cost_s=sum(row['cost_s'] for row in self.observations),
            shared_control_cost_s=total-sum(row['cost_s'] for row in self.observations),
            status=self.status,stop_reason=self.stop_reason,expected_observations=self.expected_observations,
            observations=deepcopy(self.observations),selection=deepcopy(self.selection),
            pending=deepcopy(self.pending),parent_corrected_costs=corrections,
            selected_parent_id='parent' if self.selection and self.selection['parent_confirmation_status']=='qualified' else None,
            query_count=len(self.observations),prior_measurements_used=0,
            native_anchor_path=self.observations[0].get('output') if self.observations else None)

    @classmethod
    def restore(cls, saved):
        """Rebuild the deterministic state; do not execute or reread any model."""
        instance=cls(**{key:saved[key] for key in ('seed','context','layers','query_budget',
                                                  'cost_budget_s','preparation_cost_s')})
        for row in saved['observations']:
            job=instance.advance()
            if job is None:
                raise ValueError('saved acquisition contains observations after a stop')
            instance.accept(job,row)
        if saved['pending'] is not None or saved['status']=='complete':
            instance.advance()
        if instance.pending!=saved['pending'] or instance.selection!=saved['selection']:
            raise ValueError('saved acquisition proposal/selection differs from deterministic replay')
        if saved['status']=='stopped' and saved['stop_reason']=='cost_budget' and instance.status=='running':
            instance.advance(remaining_s=0.)
        if (instance.status,instance.stop_reason)!=(saved['status'],saved['stop_reason']):
            raise ValueError('saved acquisition terminal state differs from replay')
        total=saved['total_cost_s']
        if not math.isfinite(total) or total+1e-8<instance.paid_s:
            raise ValueError('saved cost omits paid acquisition')
        instance.carried_overhead_s=max(0.,total-instance.paid_s)
        return instance
