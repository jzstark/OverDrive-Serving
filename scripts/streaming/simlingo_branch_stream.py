"""Same-process native generation comparison: serial vs same-frame LoRA graph."""
import argparse
from pathlib import Path
import random
import sys

import simlingo_fixed_modules as fixed
import simlingo_unused_logits as pruned
from socc_joint_probe import branch_patch
from branch_patterns import VARIANTS, inventory, patch
from experiment_utils import compare, clone, save
import torch


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--branch', choices=VARIANTS[1:], default='lora')
    p.add_argument('--patterns', action='store_true')
    p.add_argument('--native-replay', action='store_true')
    p.add_argument('--retain-buffers', action='store_true')
    p.add_argument('--profile-streams', action='store_true')
    opts, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    out = Path(rest[rest.index('--out')+1])
    original_trial, bank_class = fixed.stream_trial, fixed.LanguageGraphs
    holder, rows = {}, []
    class VisionMeter:
        def __init__(self, graph, events):
            self.graph, self.events = graph, events
        def replay(self):
            s, e = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            s.record()
            self.graph.replay()
            e.record()
            self.events.append((s,e))
    def trial(model, examples, records, encoder, extract, bank, vision,
              a_pixels, a_vision, policy, gate, period_ms, repeat):
        assert policy == 'serial'
        if not holder:
            side = torch.cuda.Stream()
            model.language_model.forward = bank.native
            assert opts.patterns or opts.branch in ('lora', 'mlp')
            originals = (patch(model, opts.branch, side, retain_buffers=opts.retain_buffers)
                         if opts.patterns else branch_patch(model, opts.branch, side))
            save(out/'patterns.json', dict(enabled=opts.patterns, variant=opts.branch, modules=inventory(model)))
            candidate = bank_class(model, bank.stream)
            # Multi-stream graphs keep separate pools per shape. The baseline's
            # shared-pool reuse assumes a single-stream allocation order.
            candidate.pool = None
            checks = []
            with torch.cuda.stream(bank.stream):
                for key, pack in bank.packs.items():
                    candidate(pack['x'].clone(), None, key[3], None)
            bank.stream.synchronize()
            for layer, fn in originals:
                layer.forward = fn
            candidate.allow_build = False
            serial = bank_class(model, bank.stream)
            serial.pool = None
            with torch.cuda.stream(bank.stream):
                for key, pack in bank.packs.items():
                    serial(pack['x'].clone(), None, key[3], None)
            bank.stream.synchronize()
            serial.allow_build = False
            if opts.native_replay:
                for current in (candidate, serial):
                    for pack in current.packs.values():
                        pack['graph'] = pack['graph'].owner
            # Replay both banks on identical captured input, avoiding shared-pool stale output.
            with torch.cuda.stream(bank.stream):
                for key, pack in bank.packs.items():
                    x = pack['x'].clone()
                    expected = clone(serial(x, None, key[3], None))
                    actual = candidate(x, None, key[3], None)
                    ck = compare(expected, actual)
                    assert ck['exact'] and ck['finite'], ck
                    checks.append(dict(shape=list(x.shape), check=ck))
            bank.stream.synchronize()
            holder.update(bank=candidate, serial=serial, side=side, originals=originals)
            save(out/'branch_checks.json', checks)
            save(out/'branch_options.json', vars(opts))
            for path in [Path(__file__), Path(__file__).with_name('socc_joint_probe.py'),
                         Path(__file__).with_name('branch_patterns.py')]:
                (out/path.name).write_bytes(path.read_bytes())
        order = ['serial', opts.branch]
        random.shuffle(order)
        row = dict(repeat=repeat, period_ms=period_ms, order=order)
        if opts.profile_streams and repeat >= 0:
            torch.cuda.cudart().cudaProfilerStart()
        for variant in order:
            current = holder['serial'] if variant == 'serial' else holder['bank']
            model.language_model.forward = current
            vevents=[]
            ag, bg = a_vision['graph'], vision.full['graph']
            a_vision['graph'], vision.full['graph'] = VisionMeter(ag,vevents), VisionMeter(bg,vevents)
            try:
                with torch.cuda.nvtx.range('same_frame|' + variant):
                    row[variant] = original_trial(model, examples, records, encoder, extract, current,
                        vision, a_pixels, a_vision, 'serial', gate, period_ms, repeat)
            finally:
                a_vision['graph'], vision.full['graph'] = ag, bg
            assert len(vevents)==len(examples)
            row[variant]['vision_gpu_ms']=[s.elapsed_time(e) for s,e in vevents]
        model.language_model.forward = bank
        if opts.profile_streams and repeat >= 0:
            torch.cuda.cudart().cudaProfilerStop()
        if repeat >= 0:
            rows.append(row)
            save(out/'branch_stream.json', rows)
        return row[opts.branch]
    fixed.stream_trial = trial
    pruned.main()


if __name__ == '__main__':
    main()
