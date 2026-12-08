"""Skip only the unused full-prefix vocabulary head in frozen SimLingo eval.

Greedy sampling still computes its actual adaptor logits. Driving still runs
all trajectory heads. Both measured variants use identical LoRA/position fixes.
"""
import argparse
from pathlib import Path
import random
import sys
import types

import simlingo_fixed_modules as fixed
from simlingo_interference_probe import install_lora, install_position, check_epilogue
from experiment_utils import compare, save, sha256
import torch


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--cross-heads', action='store_true')
    opts, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    out = Path(rest[rest.index('--out')+1])
    base_bank, base_vision = fixed.LanguageGraphs, fixed.VisionGraphs
    holder = {}
    class Bank(base_bank):
        def __init__(self, model, stream):
            check_epilogue(out)
            inventory, _ = install_lora(model)
            holder['position_cache'] = install_position(model)
            self.head = model.language_model.model.base_model.model.lm_head
            assert not self.head.training and isinstance(self.head, torch.nn.Linear)
            self.full_head = self.head.forward
            def empty_head(module, x):
                # An empty vocabulary axis catches accidental vocabulary use.
                # Sequence indexing in the current driving wrapper stays valid.
                return x.new_empty((*x.shape[:-1], 0))
            self.pruned_head = types.MethodType(empty_head, self.head)
            self.head.forward = self.pruned_head
            self.feature_checks = []
            super().__init__(model, stream)
            paths = [Path(__file__), Path(__file__).with_name('simlingo_interference_probe.py'),
                     Path(sys.modules[type(model.language_model.model.base_model.model).__module__].__file__),
                     Path('/home/stark/Code/overdrive_upstream/simlingo/simlingo_training/models/language_model/llm.py'),
                     Path('/home/stark/Code/overdrive_upstream/simlingo/simlingo_training/models/adaptors/adaptors.py'),
                     Path('/home/stark/Code/overdrive_upstream/simlingo/simlingo_training/models/driving.py')]
            for path in paths:
                (out/('source_'+path.name)).write_bytes(path.read_bytes())
            save(out/'head_intervention.json', dict(options=vars(opts), lora=inventory,
                head_shape=list(self.head.weight.shape), head_dtype=str(self.head.weight.dtype),
                head_shares_adaptor_weight=self.head.weight.data_ptr()==model.adaptors.language.lm_head.weight.data_ptr(),
                sources={str(path):sha256(path) for path in paths},
                scope='Evaluation-only process patch; full vocabulary logits intentionally omitted, not API-equivalent for consumers that use them.'))
            holder['bank'] = self
        def __call__(self, embeddings, attention_mask=None, return_dict=True, position_ids=None):
            ref = None
            if self.allow_build:
                # Verify every real warmup input/token, not just the first shape.
                self.head.forward = self.full_head
                try:
                    full = self.native(embeddings, attention_mask, return_dict, position_ids)
                    ref = full[0].clone()
                    full_shape = list(full[1].shape)
                    full_dtype = str(full[1].dtype)
                    del full
                finally:
                    self.head.forward = self.pruned_head
            actual = super().__call__(embeddings, attention_mask, return_dict, position_ids)
            assert actual[1].shape == (*embeddings.shape[:-1], 0)
            if ref is not None:
                check = compare(ref, actual[0])
                assert check['exact'] and check['finite'], check
                self.feature_checks.append(dict(shape=list(embeddings.shape), full_logits_shape=full_shape,
                                                full_logits_dtype=full_dtype, check=check))
            return actual
    class Vision(base_vision):
        def __init__(self, encoder, pixels, stream):
            save(out/'feature_checks.json', holder['bank'].feature_checks)
            if opts.validate_only:
                print('VALIDATION COMPLETE', len(holder['bank'].feature_checks), flush=True)
                raise SystemExit(0)
            super().__init__(encoder, pixels, stream)
    fixed.LanguageGraphs, fixed.VisionGraphs = Bank, Vision
    if opts.cross_heads:
        original_trial = fixed.stream_trial
        results = []
        def trial(model, examples, records, encoder, extract, bank, vision,
                  a_pixels, a_vision, policy, gate, period_ms, repeat):
            if 'full_bank' not in holder:
                bank.head.forward = bank.full_head
                model.language_model.forward = bank.native
                full_bank = base_bank(model, bank.stream)
                with torch.cuda.stream(bank.stream):
                    for key, pack in bank.packs.items():
                        full_bank(pack['x'].clone(), None, key[3], None)
                bank.stream.synchronize()
                full_bank.allow_build = False
                holder['full_bank'] = full_bank
                bank.head.forward = bank.pruned_head
                save(out/'full_bank_checks.json', full_bank.checks)
            order = ['full_head', 'pruned_head']
            random.shuffle(order)
            row = dict(order=order, policy=policy, gate=gate, period_ms=period_ms, repeat=repeat)
            for variant in order:
                current = bank if variant=='pruned_head' else holder['full_bank']
                model.language_model.forward = current
                row[variant] = original_trial(model, examples, records, encoder, extract, current,
                    vision, a_pixels, a_vision, policy, gate, period_ms, repeat)
            model.language_model.forward = bank
            if repeat >= 0:
                results.append(row)
                save(out/'head_cross.json', results)
            return row['pruned_head']
        fixed.stream_trial = trial
    fixed.main()


if __name__ == '__main__':
    main()
