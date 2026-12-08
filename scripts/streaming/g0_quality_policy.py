"""Small quality-guided proposal policy over the shared raw declaration.

Inputs are paid, condition-scoped observations. Predicted cost/event unions rank
proposals; only measured, qualified full-program observations are eligible. No GPU or G2
result reader is imported.
"""
from collections import deque
from copy import deepcopy
from itertools import combinations
import math
import random
import time

from g0_full_space import domains, identity, normalize_for_overdrive

CONSTANTS = dict(beam_width=16, risk_weights=[0., .25, 1., 4.],
                 raw_every=4, repair_top_layers=4, queue_rotation=['beam','repair','outer'])


def event_bits(context, events):
    samples=context['sample_ids']
    if not isinstance(samples,list) or any(not isinstance(s,str) for s in samples) or len(samples)!=len(set(samples)):
        raise ValueError('context sample IDs must be distinct strings')
    if events is None: return None
    if not isinstance(events,list) or any(not isinstance(s,str) for s in events) or len(events)!=len(set(events)) or not set(events)<=set(samples):
        raise ValueError('event IDs must be a distinct subset of the context sample IDs')
    positions={sample:i for i,sample in enumerate(samples)}
    return sum(1<<positions[sample] for sample in events)


def rank(node, parent_loss, sample_count, weight):
    scale=parent_loss if parent_loss>0 else 1.
    return (max(0.,parent_loss+node['delta'])/scale + weight*node['events'].bit_count()/max(1,sample_count),
            node['events'].bit_count(), node['delta'], tuple(node['choices']))


def cost_delta(cell, parent):
    return cell.get('paired_loss_delta',cell['loss']-parent['loss'])


def normalize_observation(original):
    row=deepcopy(original);context=row['context']
    for old,new in [('contract','contract_identity'),('task','task_identity')]:
        if old in context:
            if new in context and context[new]!=context[old]: raise ValueError('conflicting context aliases')
            context[new]=context.pop(old)
    row.setdefault('source_observation_sha256',identity(original))
    return row


def adapt_g2(observations, corrections=(), *, selected_parent_id, native_anchor_id=None):
    """Normalize supplied G2 rows in memory; never read a campaign/result path."""
    rows=[normalize_observation(original) for original in observations]
    by_id={r['observation_id']:r for r in rows}
    if len(by_id)!=len(rows): raise ValueError('duplicate G2 observation IDs')
    for correction in corrections:
        row=by_id[correction['observation_id']]
        if row['layer']!=correction['layer'] or row['precision']!=correction['precision']:
            raise ValueError('cost correction names another intervention')
        ids=correction['parent_observations'];parents=[by_id[oid] for oid in ids]
        if correction['method']=='nearest_parent' and len(ids)==1: weights=[1.]
        elif correction['method']=='linear_interpolation' and len(ids)==2:
            left,right=[p['measurement_midpoint_epoch'] for p in parents]
            w=(row['measurement_midpoint_epoch']-left)/(right-left) if right!=left else 0.
            weights=[1-w,w]
        else: raise ValueError('unknown cost correction method')
        if any(w<0 or w>1 for w in weights): raise ValueError('cost correction extrapolates beyond its parents')
        parent_loss=sum(w*p['loss'] for w,p in zip(weights,parents))
        if not all(math.isclose(a,b,abs_tol=1e-8) for a,b in (
            (row['loss'],correction['measured_ms']),(parent_loss,correction['parent_ms']),
            (row['loss']-parent_loss,correction['delta_ms']))):
            raise ValueError('cost correction is not reproducible from supplied paid rows')
        row.update(paired_loss_delta=row['loss']-parent_loss,cost_parent_ids=ids,cost_parent_weights=weights,
                   cost_correction_sha256=identity(correction))
    if native_anchor_id is None:
        native=[r for r in rows if r['role']=='native']
    else:
        native=[by_id[native_anchor_id]]
        anchor=native[0]
        if anchor['role']!='native':
            if anchor.get('role')!='control' or anchor.get('origin_observation_id')!=native_anchor_id:
                raise ValueError('explicit native control lacks matching original observation provenance')
            copies=[r for r in rows if r['observation_id']==native_anchor_id
                    or r.get('origin_observation_id')==native_anchor_id]
            if len(copies)!=1: raise ValueError('native origin is imported more than once')
    reference=by_id[selected_parent_id]
    if len(native)!=1 or not reference['qualified'] or reference['loss'] is None:
        raise ValueError('G2 import needs one native and an explicitly selected qualified parent')
    interventions=[r for r in rows if r['role']=='intervention']
    auxiliary=[r for r in rows if r['role']=='parent_refresh' and r['candidate']==reference['candidate']]
    assigned={r['observation_id'] for r in native+interventions+auxiliary+[reference]}
    controls=[r for r in rows if r['observation_id'] not in assigned]
    return dict(reference=reference,records=interventions,auxiliary_records=auxiliary,
                control_records=controls,native_anchor=native[0])


def beam_assignments(profile, layer_keys, fields):
    """Keep up to 16 states, including each available current precision."""
    reference=profile['reference']; parent=reference['candidate']['parameters']
    count=len(reference['context']['sample_ids']);base=reference['loss']
    beam=[dict(choices=[],delta=0.,events=event_bits(reference['context'],reference['event_sample_ids']),evidence=[])]
    sizes=[]
    for index,key in enumerate(layer_keys):
        children=[]
        for node in beam:
            for precision in fields[key]:
                cell=profile['cells'].get((index,precision))
                if precision==parent[key]: delta=0.;events=0;evidence=[]
                elif cell is not None:
                    delta=cost_delta(cell,reference);events=event_bits(cell['context'],cell['event_sample_ids'])
                    evidence=[cell['observation_id']]+cell.get('cost_parent_ids',
                        [cell['cost_parent_id']] if 'cost_parent_id' in cell else [])
                else: continue
                children.append(dict(choices=node['choices']+[precision],delta=node['delta']+delta,
                    events=node['events']|events,evidence=node['evidence']+evidence))
        selected={}
        def retain(node):
            if len(selected)<CONSTANTS['beam_width']: selected.setdefault(tuple(node['choices']),node)
        unchanged=tuple(parent[k] for k in layer_keys[:index+1])
        retain(next(node for node in children if tuple(node['choices'])==unchanged))
        ranked=[sorted(children,key=lambda n,w=w:rank(n,base,count,w)) for w in CONSTANTS['risk_weights']]
        for ordered in ranked:
            for precision in fields[key]:
                node=next((n for n in ordered if n['choices'][-1]==precision),None)
                if node is not None: retain(node)
        for position in range(len(children)):
            for ordered in ranked: retain(ordered[position])
            if len(selected)>=CONSTANTS['beam_width']: break
        beam=list(selected.values());sizes.append(len(beam))
    # Interleave cheap and low-event results, rather than selecting one risk weight.
    ordered=[sorted(beam,key=lambda n,w=w:rank(n,base,count,w)) for w in CONSTANTS['risk_weights']]
    result={}
    for index in range(len(beam)):
        for rows in ordered: result.setdefault(tuple(rows[index]['choices']),rows[index])
    return list(result.values()),sizes


class QualityPolicy:
    def __init__(self, reference, records, *, seed, query_budget, cost_budget_s, layers=32, space=None,
                 auxiliary_records=(), native_anchor=None,preparation_cost_s=0.,control_records=()):
        if query_budget<1 or not math.isfinite(cost_budget_s) or cost_budget_s<=0:
            raise ValueError('positive finite budgets required')
        self.fields=deepcopy(space if space is not None else domains(layers))
        self.layer_keys=[k for k in self.fields['layerwise'] if k not in self.fields['legacy']]
        if len(self.layer_keys)!=layers: raise ValueError('layer count differs from declared layer fields')
        self.common=[k for k in self.fields['legacy'] if k in self.fields['layerwise']]
        self.query_budget,self.cost_budget_s=query_budget,cost_budget_s
        if not math.isfinite(preparation_cost_s) or preparation_cost_s<0: raise ValueError('invalid preparation cost')
        self.preparation_cost_s=preparation_cost_s
        self.seed=seed;self.rng=random.Random(seed)
        self.layers=layers;self.rule_cpu_s=0.;self.normalizations=[];self.alias_skips=[];self.canonical_seen=set()
        self.observations={};self.billing={};self.profiles={}
        self.proposals=[];self.observed_proposals={};self.pending=None
        self.queues={name:deque() for name in CONSTANTS['queue_rotation']}
        self.joint_seen=set();self.outer_expanded=set();self.incumbent=None
        self.native_done=False;self.after_anchor=0;self.rotation=0
        self.stop_reason=None
        self.context=deepcopy(reference['context'])
        for record in control_records: self.register(record,'outer_control')
        for record in auxiliary_records:
            if record['candidate']!=reference['candidate']: raise ValueError('auxiliary parent differs from profile parent')
            self.register(record,'profile_reference')
        self.add_profile(reference,records)
        if native_anchor is not None:
            if native_anchor['candidate']!=self.default('legacy') or native_anchor['context']!=self.context:
                raise ValueError('paid native anchor differs from common start or measurement context')
            self.register(native_anchor,'native_anchor');self.native_done=True
            self.joint_seen.add(identity(native_anchor['candidate']))
            if not native_anchor['qualified'] and self.stop_reason is None:
                self.stop_reason='native_anchor_failed'

    def default(self,family):
        return dict(family=family,parameters={k:values[0] for k,values in self.fields[family].items()})

    def check_candidate(self,candidate):
        family=candidate['family'];values=candidate['parameters']
        if family not in self.fields or set(values)!=set(self.fields[family]):
            raise ValueError('candidate fields differ from the raw declaration')
        if any(not any(type(v) is type(x) and v==x for x in self.fields[family][k]) for k,v in values.items()):
            raise ValueError('candidate outside the shared raw declaration')

    def register(self,record,origin):
        record=deepcopy(record);oid=record['observation_id']
        if not isinstance(oid,str) or not oid: raise ValueError('observation ID required')
        if oid in self.observations:
            if self.observations[oid]!=record: raise ValueError('conflicting observation ID '+oid)
            return False
        self.check_candidate(record['candidate'])
        context=record['context']
        if not {'source_identity','sample_ids','contract_identity','task_identity'}<=set(context):
            raise ValueError('incomplete measurement context')
        if context!=self.context: raise ValueError('observation belongs to a different measurement task')
        if not context['sample_ids']: raise ValueError('empty development sample context')
        bits=event_bits(context,record['event_sample_ids'])
        if not math.isfinite(record['cost_s']) or record['cost_s']<0: raise ValueError('invalid paid cost')
        loss=record['loss']
        if loss is not None and (not math.isfinite(loss) or loss<0): raise ValueError('invalid loss')
        if record['qualified'] and (loss is None or bits is None): raise ValueError('qualified result needs measured loss and events')
        if not isinstance(record['qualified'],bool): raise ValueError('qualified must be boolean')
        self.observations[oid]=record;self.billing[oid]=origin
        self.joint_seen.add(identity(record['candidate']))
        normalized=self.normalize(record['candidate'],origin='paid_observation:'+oid)
        self.canonical_seen.add(normalized['canonical_key'])
        if record['status']=='infrastructure_failure': self.stop_reason='infrastructure_failure'
        elif record['qualified'] and (self.incumbent is None or loss<self.incumbent['loss']):
            self.incumbent=deepcopy(record)
        return True

    def normalize(self,candidate,origin):
        started=time.perf_counter()
        try:
            result=normalize_for_overdrive(candidate,self.layers)
            canonical=result['candidate'];rules=result['rules'];native_reasons=[]
        except ValueError as exc:
            canonical=deepcopy(candidate);rules=[];native_reasons=exc.args[0]
        elapsed=time.perf_counter()-started;self.rule_cpu_s+=elapsed
        receipt=dict(raw_candidate=deepcopy(candidate),canonical_candidate=canonical,
            raw_key=identity(candidate),canonical_key=identity(canonical),rules=rules,
            native_reasons=native_reasons,cpu_s=elapsed,origin=origin)
        self.normalizations.append(deepcopy(receipt))
        return receipt

    def add_profile(self,reference,records):
        if reference['context']!=self.context: raise ValueError('profile belongs to a different measurement task')
        self.register(reference,'profile_reference')
        if reference['candidate']['family']!='layerwise' or reference['loss'] is None or reference['event_sample_ids'] is None:
            raise ValueError('profile parent requires layerwise measurements and an event set')
        scope=identity(dict(parent=reference['candidate'],context=reference['context'],parent_id=reference['observation_id']))
        if scope in self.profiles:
            # Re-imported IDs remain idempotent; new cells need a new explicit profile.
            for record in records:
                if record['observation_id'] not in self.observations: raise ValueError('profile already registered')
                self.register(record,'profile_intervention')
            return scope
        cells={}
        parent=reference['candidate']['parameters']
        for record in records:
            self.register(record,'profile_intervention')
            layer=record['layer'];precision=record['precision']
            if not isinstance(layer,int) or not 0<=layer<len(self.layer_keys): raise ValueError('invalid intervention layer')
            key=self.layer_keys[layer]
            if record['parent_id']!=reference['observation_id'] or record['context']!=reference['context']:
                raise ValueError('singleton parent or measurement context differs')
            expected=deepcopy(reference['candidate']);expected['parameters'][key]=precision
            if record['candidate']!=expected or precision==parent[key]:
                raise ValueError('singleton must change exactly one declared layer')
            if (layer,precision) in cells and cells[(layer,precision)]['observation_id']!=record['observation_id']:
                raise ValueError('replicate cells require explicit aggregation')
            if 'paired_loss_delta' in record:
                ids=record.get('cost_parent_ids',[record.get('cost_parent_id')])
                weights=record.get('cost_parent_weights',[1.])
                parents=[self.observations.get(oid) for oid in ids]
                if (len(weights)!=len(parents) or not parents or any(not math.isfinite(w) or w<0 for w in weights)
                        or not math.isclose(sum(weights),1.) or record['loss'] is None
                        or any(p is None or p['candidate']!=reference['candidate'] or p['context']!=reference['context']
                               or p['loss'] is None for p in parents)
                        or not math.isfinite(record['paired_loss_delta'])):
                    raise ValueError('paired cost needs an observed matching reference')
                expected_delta=record['loss']-sum(w*p['loss'] for w,p in zip(weights,parents))
                if not math.isclose(expected_delta,record['paired_loss_delta'],abs_tol=1e-8):
                    raise ValueError('paired cost difference does not match its paid references')
            if record['loss'] is not None and record['event_sample_ids'] is not None and record['status']!='infrastructure_failure':
                cells[(layer,precision)]=deepcopy(record)
        profile=dict(reference=deepcopy(reference),cells=cells)
        self.profiles[scope]=profile
        nodes,sizes=beam_assignments(profile,self.layer_keys,self.fields['layerwise'])
        profile['beam_sizes']=sizes
        for node in nodes:
            candidate=deepcopy(reference['candidate'])
            candidate['parameters'].update(zip(self.layer_keys,node['choices']))
            self.queues['beam'].append(dict(candidate=candidate,origin='beam',scope_key=scope,
                evidence_ids=[reference['observation_id']]+node['evidence'],
                predicted_loss=reference['loss']+node['delta'],event_union_bits=node['events'],
                prediction_role='ranking_only; joint measurement required'))
        return scope

    @property
    def paid_s(self): return self.preparation_cost_s+self.rule_cpu_s+sum(r['cost_s'] for r in self.observations.values())

    def random_proposal(self):
        family=self.rng.choice(list(self.fields))
        candidate=dict(family=family,parameters={k:self.rng.choice(values) for k,values in self.fields[family].items()})
        return dict(candidate=candidate,origin='raw_exploration',evidence_ids=[])

    def outer_neighborhood(self,candidate):
        for key in self.common:
            for value in self.fields[candidate['family']][key]:
                if value==candidate['parameters'][key]: continue
                proposal=deepcopy(candidate);proposal['parameters'][key]=value
                yield proposal
        for family in self.fields:
            if family==candidate['family']: continue
            proposal=self.default(family)
            proposal['parameters'].update({k:candidate['parameters'][k] for k in self.common})
            yield proposal

    def fill_outer(self):
        candidate=self.incumbent['candidate'] if self.incumbent else self.default('legacy')
        key=identity(candidate)
        if key in self.outer_expanded: return
        self.outer_expanded.add(key)
        evidence=[self.incumbent['observation_id']] if self.incumbent else []
        for neighbor in self.outer_neighborhood(candidate):
            self.queues['outer'].append(dict(candidate=neighbor,origin='outer',evidence_ids=evidence))

    def pop_queue(self,name):
        if name=='outer': self.fill_outer()
        while self.queues[name]:
            proposal=self.queues[name].popleft()
            if identity(proposal['candidate']) not in self.joint_seen: return proposal
        return None

    def propose(self):
        if self.pending is not None: return deepcopy(self.pending)
        if self.stop_reason: return None
        if len(self.observations)>=self.query_budget:
            self.stop_reason='query_budget';return None
        if self.paid_s>=self.cost_budget_s:
            self.stop_reason='cost_budget';return None
        next_step=self.after_anchor+1
        reserved=self.native_done and next_step%CONSTANTS['raw_every']==0
        order=CONSTANTS['queue_rotation'];slot=self.rotation%len(order)
        while True:
            if not self.native_done:
                proposal=dict(candidate=self.default('legacy'),origin='native_anchor',evidence_ids=[])
            elif reserved:
                proposal=self.random_proposal()
            else:
                proposal=None
                for name in order[slot:]+order[:slot]:
                    proposal=self.pop_queue(name)
                    if proposal is not None: break
                if proposal is None: proposal=self.random_proposal()
            normalized=self.normalize(proposal['candidate'],origin='proposal:'+proposal['origin'])
            if normalized['canonical_key'] in self.canonical_seen:
                self.alias_skips.append(dict(**normalized,proposal_origin=proposal['origin']))
                if not self.native_done:
                    raise ValueError('a paid native candidate must be supplied as native_anchor')
                if self.paid_s>=self.cost_budget_s:
                    self.stop_reason='cost_budget';return None
                continue
            break
        if self.paid_s>=self.cost_budget_s:
            self.stop_reason='cost_budget';return None
        if self.native_done:
            self.after_anchor=next_step
            if not reserved: self.rotation+=1
        raw=deepcopy(proposal['candidate'])
        # The native anchor is the exact common raw start; later proposals use aliases.
        if proposal['origin']!='native_anchor': proposal['candidate']=normalized['canonical_candidate']
        proposal.update(proposal_id='joint_'+str(len(self.proposals)+1),raw_candidate=raw,
            raw_key=normalized['raw_key'],canonical_key=normalized['canonical_key'],rules=normalized['rules'],
            native_reasons=normalized['native_reasons'],candidate_key=identity(proposal['candidate']),
            remaining_s=max(0.,self.cost_budget_s-self.paid_s),remaining_queries=self.query_budget-len(self.observations),
            joint_measurement_required=True,context=deepcopy(self.context))
        if proposal['candidate']['family']=='layerwise' and 'scope_key' not in proposal:
            scope=max(self.profiles,key=lambda s:sum(proposal['candidate']['parameters'][k]==
                self.profiles[s]['reference']['candidate']['parameters'][k] for k in self.common))
            parent=self.profiles[scope]['reference']
            proposal.update(scope_key=scope,profile_transfer=any(proposal['candidate']['parameters'][k]!=
                parent['candidate']['parameters'][k] for k in self.common))
            proposal['evidence_ids']=proposal['evidence_ids']+[parent['observation_id']]
        self.proposals.append(deepcopy(proposal));self.pending=proposal
        return deepcopy(proposal)

    def repairs(self,proposal,record):
        scope=proposal.get('scope_key')
        if scope not in self.profiles or record['candidate']['family']!='layerwise' or not record['event_sample_ids']: return
        profile=self.profiles[scope];parent=profile['reference'];values=record['candidate']['parameters']
        if record['context']!=parent['context']: return
        failed=event_bits(record['context'],record['event_sample_ids']);ranked=[]
        for layer,key in enumerate(self.layer_keys):
            if values[key]==parent['candidate']['parameters'][key]: continue
            cell=profile['cells'].get((layer,values[key]))
            overlap=(event_bits(cell['context'],cell['event_sample_ids'])&failed).bit_count() if cell else 0
            cost=max(0.,-cost_delta(cell,parent)) if cell else float('inf')
            ranked.append((-overlap,cost,layer))
        top=[r[2] for r in sorted(ranked)[:CONSTANTS['repair_top_layers']]]
        for count in (1,2):
            for indices in combinations(top,count):
                candidate=deepcopy(record['candidate'])
                for layer in indices:
                    key=self.layer_keys[layer];candidate['parameters'][key]=parent['candidate']['parameters'][key]
                self.queues['repair'].append(dict(candidate=candidate,origin='repair',scope_key=scope,
                    repair_layers=list(indices),evidence_ids=[record['observation_id'],parent['observation_id']],
                    profile_transfer=any(values[k]!=parent['candidate']['parameters'][k] for k in self.common)))

    def observe(self,proposal,paid_result):
        pid=proposal['proposal_id'];record=normalize_observation(paid_result)
        if pid in self.observed_proposals:
            if self.observed_proposals[pid]!=record['observation_id']: raise ValueError('proposal already observed')
            self.register(record,'joint');return
        if self.pending is None or proposal!=self.pending: raise ValueError('observation does not match pending proposal')
        if record['candidate']!=proposal['candidate']: raise ValueError('result candidate differs from proposal')
        if record['context']!=proposal['context']: raise ValueError('joint result belongs to a different measurement task')
        if record['observation_id'] in self.observations: raise ValueError('new joint measurement needs a new paid observation ID')
        self.register(record,'joint');self.observed_proposals[pid]=record['observation_id']
        self.joint_seen.add(proposal['raw_key']);self.pending=None
        if proposal['origin']=='native_anchor':
            self.native_done=True
            if not record['qualified'] and self.stop_reason is None: self.stop_reason='native_anchor_failed'
        if record['status']=='infrastructure_failure': return
        if record['qualified']:
            if self.incumbent is None or record['loss']<self.incumbent['loss']:
                self.incumbent=deepcopy(record)
        else: self.repairs(proposal,record)

    def receipt(self):
        costs={kind:sum(r['cost_s'] for oid,r in self.observations.items() if self.billing[oid]==kind)
               for kind in ('profile_reference','profile_intervention','outer_control','native_anchor','joint')}
        return dict(constants=deepcopy(CONSTANTS),seed=self.seed,query_count=len(self.observations),paid_s=self.paid_s,
            preparation_cost_s=self.preparation_cost_s,
            rule_cpu_s=self.rule_cpu_s,rule_cpu_is_part_of_controller=True,
            normalizations=deepcopy(self.normalizations),alias_skips=deepcopy(self.alias_skips),
            cost_by_role=costs,query_count_by_role={kind:sum(v==kind for v in self.billing.values()) for kind in costs},
            budgets=dict(queries=self.query_budget,seconds=self.cost_budget_s),stop_reason=self.stop_reason,
            incumbent=deepcopy(self.incumbent),proposals=deepcopy(self.proposals),
            paid_observations=deepcopy(list(self.observations.values())),proposal_observation_ids=dict(self.observed_proposals),
            profiles={key:dict(parent_id=p['reference']['observation_id'],measured_cells=len(p['cells']),
                possible_alternative_cells=sum(len(self.fields['layerwise'][k])-1 for k in self.layer_keys),
                beam_sizes=p['beam_sizes']) for key,p in self.profiles.items()})
