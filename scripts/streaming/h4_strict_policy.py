"""Warm sensitivity proposals with a separate expanded-development incumbent."""
from collections import deque
from copy import deepcopy
from itertools import combinations

from g0_quality_policy import QualityPolicy, cost_delta
from h4_staged_quality import event_limit, risk_weights


class StrictPolicy:
    def __init__(self, alpha, **kwargs):
        self.alpha=str(alpha);self.limit=event_limit(self.alpha)
        self.engine=QualityPolicy(**kwargs)
        if self.engine.stop_reason == "native_anchor_failed": raise ValueError("G2 native evidence failed")
        self.inherited_count=len(self.engine.observations)
        self.incumbent=None;self.results=[]
        # Earlier 32-group observations remain paid proposal evidence. The new
        # task must actually evaluate native and every potential delivered winner.
        self.engine.incumbent=None;self.engine.native_done=False
        self.engine.canonical_seen.clear();self.engine.joint_seen.clear()
        self.engine.stop_reason=None
        self.reorder_beam()

    def reorder_beam(self):
        """Risk-specific order of the existing bounded beam; no new assertions."""
        weight=risk_weights(self.alpha)[-1]
        count=len(self.engine.context['sample_ids'])
        def score(proposal):
            ref=self.engine.profiles[proposal['scope_key']]['reference']
            return (max(0.,proposal['predicted_loss'])/max(1.,ref['loss'])+
                    weight*proposal['event_union_bits'].bit_count()/count,
                    proposal['event_union_bits'].bit_count())
        self.engine.queues['beam']=deque(sorted(self.engine.queues['beam'],key=score))

    def propose(self):
        return self.engine.propose()

    def observe(self,proposal,result,*,observation_id,cost_s):
        if result['candidate']!=proposal['candidate']:raise ValueError('screen belongs to another candidate')
        if result['alpha']!=self.alpha:raise ValueError('screen uses another risk budget')
        if result['status']=='incomplete':raise ValueError('incomplete screen cannot close a proposal')
        qualified=result['qualified']
        if qualified and (len(result['checked_ids'])!=256 or result['event_count']>self.limit or result['loss'] is None):
            raise ValueError('expanded incumbent requires complete256 qualification')
        stages=result['stages'];first=stages[0]['row']
        known=set(self.engine.context['sample_ids'])
        # Explicit projection for the old profile's attribution, never a claim
        # that extra-domain event sensitivity is zero.
        projected=sorted(set(result['event_ids'])&known)
        feedback=dict(observation_id=observation_id,candidate=deepcopy(proposal['candidate']),
            context=deepcopy(self.engine.context),loss=first.get('loss'),event_sample_ids=projected,
            qualified=qualified,status='ok' if qualified else result['status'],cost_s=cost_s,
            projection_role='32-group proposal feedback; delivery qualification is complete256',
            expanded_screen=deepcopy(result),extra_event_ids=sorted(set(result['event_ids'])-known),
            extra_layer_attribution='unknown')
        self.engine.observe(proposal,feedback)
        actual=dict(observation_id=observation_id,candidate=deepcopy(proposal['candidate']),qualified=qualified,
            loss=result['loss'],cost_s=cost_s,alpha=self.alpha,screen=deepcopy(result))
        self.results.append(actual)
        if qualified and (self.incumbent is None or actual['loss']<self.incumbent['loss']):self.incumbent=deepcopy(actual)
        # The next outer neighbourhood follows the actual complete256 winner.
        if self.incumbent is None:self.engine.incumbent=None
        else:self.engine.incumbent=deepcopy(self.engine.observations[self.incumbent['observation_id']])
        if not qualified and not projected and feedback['extra_event_ids']:
            self.unknown_event_repairs(proposal,feedback)

    def unknown_event_repairs(self,proposal,feedback):
        scope=proposal.get('scope_key')
        if scope not in self.engine.profiles or proposal['candidate']['family']!='layerwise':return
        profile=self.engine.profiles[scope];parent=profile['reference'];values=proposal['candidate']['parameters']
        changed=[]
        for layer,key in enumerate(self.engine.layer_keys):
            if values[key]==parent['candidate']['parameters'][key]:continue
            cell=profile['cells'].get((layer,values[key]))
            penalty=max(0.,-cost_delta(cell,parent)) if cell else float('inf')
            changed.append((penalty,layer))
        top=[layer for _,layer in sorted(changed)[:4]]
        for count in (1,2):
            for layers in combinations(top,count):
                candidate=deepcopy(proposal['candidate'])
                for layer in layers:
                    key=self.engine.layer_keys[layer];candidate['parameters'][key]=parent['candidate']['parameters'][key]
                self.engine.queues['repair'].append(dict(candidate=candidate,origin='repair',scope_key=scope,
                    repair_layers=list(layers),evidence_ids=[feedback['observation_id'],parent['observation_id']],
                    attribution='unknown_extra_domain; revert by measured cost only'))

    def receipt(self):
        return dict(alpha=self.alpha,final_population=256,allowed_events=self.limit,
            risk_weights=risk_weights(self.alpha),beam_membership='same bounded beam; alpha changes ordering',
            inherited_observations=self.inherited_count,incumbent=deepcopy(self.incumbent),
            screened_results=deepcopy(self.results),proposal_engine=self.engine.receipt(),
            proposal_engine_incumbent_role='projection used only for proposing next outer neighbourhood')
