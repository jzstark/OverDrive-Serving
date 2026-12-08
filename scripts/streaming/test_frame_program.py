import copy
import json
from pathlib import Path
import unittest
from frame_program import analyze, instantiate, influence, validate
from interaction_spaces import space

DIR = Path(__file__).parent/'program_descriptions'


def load(name):
    return json.loads((DIR/(name+'.json')).read_text())


class ScopeTests(unittest.TestCase):
    def decisions(self, p, kind, stage):
        return [d for d in analyze(p)['decisions'] if d['kind']==kind and d['stage']==stage]

    def test_five_models_and_source_paths(self):
        root=Path(__file__).resolve().parents[2]
        for path in DIR.glob('*.json'):
            p=json.loads(path.read_text());validate(p)
            for s in p['stages']:
                self.assertTrue((root/s['source']).is_file(),s['source'])

    def test_vision_reuse_of_frozen_random_result(self):
        p=load('safeauto')
        self.assertEqual(self.decisions(p,'reuse','vision')[0]['target_scope'],'request')
        self.assertFalse(self.decisions(p,'reuse','prepare'))
        self.assertTrue(self.decisions(p,'retain_history','prepare'))

    def test_changed_pixels_invalidate_reuse(self):
        p=load('safeauto');p['values']['pixels']['scope']='question'
        self.assertFalse(self.decisions(p,'reuse','vision'))

    def test_unknown_effect_not_assumed_pure(self):
        p=load('safeauto');p['stages'][1]['effects_complete']=False
        self.assertFalse(self.decisions(p,'reuse','vision'))
        self.assertLess(len(instantiate(p)['candidates']),40)

    def test_delete_only_unconsumed_head(self):
        p=load('simlingo')
        self.assertTrue(self.decisions(p,'delete','unused_vocabulary'))
        p['observable_outputs'].append('full_logits')
        self.assertFalse(self.decisions(p,'delete','unused_vocabulary'))

    def test_alias_write_keeps_history(self):
        p=load('alpamayo')
        p['states']['alias_view']=dict(scope='frame',alias='history_prefix',future_readers=[],reset=None)
        s=next(s for s in p['stages'] if s['id']=='generate');s['writes']=['alias_view']
        self.assertTrue(self.decisions(p,'retain_history','generate'))
        self.assertFalse(self.decisions(p,'optional_output_work','generate'))

    def test_history_transitive_ancestry_and_commit(self):
        p=load('alpamayo');a=analyze(p)
        self.assertEqual(a['retained_stages'],['commit','ingest','prepare','vision'])
        self.assertTrue(self.decisions(p,'optional_output_work','generate'))
        self.assertFalse(self.decisions(p,'optional_output_work','commit'))

    def test_kept_reader_of_optional_write_blocks_omission(self):
        p=load('alpamayo')
        self.assertTrue(self.decisions(p,'optional_output_work','generate'))
        s=next(s for s in p['stages'] if s['id']=='commit');s['reads']=s['reads']+['generation_tail']
        self.assertFalse(self.decisions(p,'optional_output_work','generate'))
        self.assertTrue(any(d['kind']=='blocked' and d['stage']=='generate' and d.get('operation')=='omit_output'
                            for d in analyze(p)['decisions']))

    def test_rng_not_reset_blocks_generation_omission(self):
        p=load('alpamayo');p['states']['sampling_rng']['reset']=None
        self.assertFalse(self.decisions(p,'optional_output_work','generate'))

    def test_later_question_dependency_is_visible(self):
        p=load('safeauto')
        self.assertTrue(self.decisions(p,'retain_within_scope','append_answer'))
        self.assertIn('prompt',analyze(p)['consumers']['features'])

    def test_prefix_requires_embedding_and_position_contract(self):
        p=load('safeauto');s=next(s for s in p['stages'] if s['id']=='prefill')
        self.assertTrue(self.decisions(p,'guarded_prefix_reuse','prefill'))
        s['prefix']['match']='text'
        self.assertFalse(self.decisions(p,'guarded_prefix_reuse','prefill'))
        self.assertFalse(any(r['options']['prefix'] for r in instantiate(p)['candidates']))

    def test_prefix_unknown_effect_or_training_rejected(self):
        for change in ('unknown', 'training'):
            p=load('safeauto');s=next(s for s in p['stages'] if s['id']=='prefill')
            if change=='unknown':s['effects_complete']=False
            else:s['prefix']['evaluation']='training'
            self.assertFalse(self.decisions(p,'guarded_prefix_reuse','prefill'))

    def test_numeric_composition_stays_numeric(self):
        c=instantiate(load('safeauto'))
        self.assertEqual(c['contract_targets']['1_1_nf4_1_1'],'numeric')
        self.assertEqual(c['contract_targets']['1_0_fp16_0_0'],'exact_target')

    def test_registration_guard_not_generic_purity(self):
        p=load('minddrive')
        self.assertTrue(self.decisions(p,'guarded_initialization','token_setup'))
        self.assertFalse(self.decisions(p,'hoist','token_setup'))

    def test_catalogs_reconstructed_from_rules(self):
        for name in ('safeauto','minddrive','impromptu'):
            old=space(name);new=instantiate(load(name))
            self.assertEqual(old['reference'],new['reference'])
            self.assertEqual(old['candidates'],new['candidates'])
            self.assertEqual(old['raw_count'],new['raw_count'])

    def test_static_metadata_hoist_invalidated_by_dynamic_input(self):
        p=load('safeauto')
        self.assertTrue(self.decisions(p,'hoist','scales'))
        p['values']['quant_metadata']['scope']='token'
        self.assertFalse(self.decisions(p,'hoist','scales'))

    def test_reject_cycles(self):
        p=load('safeauto');p['scopes']['deployment']='token'
        with self.assertRaises(ValueError):validate(p)
        p=load('safeauto');p['states']['python_rng']['alias']='conversation';p['states']['conversation']['alias']='python_rng'
        with self.assertRaises(ValueError):validate(p)

    def test_influence_is_not_a_proof_of_independence(self):
        edges=influence(load('minddrive'))
        cross=next(e for e in edges if e['factors']==['camera','compile'])
        self.assertEqual(cross['strength'],'probe')
        self.assertFalse(cross['hard_independence'])

if __name__=='__main__':unittest.main()
