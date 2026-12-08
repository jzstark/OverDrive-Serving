"""Run the packaged OverDrive search and qualifier on disjoint, serial Alpamayo segments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'overdrive'))
from overdrive.backends.flashdrive import FlashDrive, MODEL, SOURCE
from overdrive.evaluator import Evaluator
from overdrive.program import load_program
from overdrive.qualifier import qualify
from overdrive.space import Space
from overdrive.structure import StructureSearch

PROGRAM = ROOT / 'overdrive/examples/alpamayo/alpamayo.py'
INPUT = ROOT / 'inputs/alpamayo-primary'
OUT = ROOT / 'runs/streaming/alpamayo_single_frame_20261130'
DEV = list(range(6, 30, 2))
UNSEEN = list(range(86, 110, 2))
CONFIRM = list(range(142, 174, 2))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def setup():
    cache = OUT / 'cache'
    if not cache.exists():
        prior = ROOT / 'runs/streaming/history_retention_20261107/cache'
        if prior.exists():
            shutil.copytree(prior, cache)
        else:
            cache.mkdir(parents=True)
    FlashDrive.env = dict(FlashDrive.env, TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
                          TRITON_CACHE_DIR=str(cache / 'triton'), OMP_NUM_THREADS='24',
                          MKL_NUM_THREADS='24', OPENBLAS_NUM_THREADS='1')
    os.environ.update(FlashDrive.env)
    os.environ['PATH'] = str(Path(FlashDrive.python).parent) + os.pathsep + os.environ['PATH']


class SegmentEvaluator(Evaluator):
    """Warm the history outside the counted population; all requested targets are scored."""
    def measure(self, theta, inputs, frames, warmup=3):
        warm = list(range(frames[0] - 6, frames[0], 2))
        row = super().measure(theta, inputs, warm + list(frames), warmup)
        if row['status'] == 'ok':
            assert [o['frame'] for o in row['outputs']] == list(frames)
        return row


def search():
    p = load_program(PROGRAM)
    space = Space.build(p.load_spec(), FlashDrive())
    ev = SegmentEvaluator(p, PROGRAM, FlashDrive, log_path=OUT / 'workers.log')
    log = lambda text: print(text, flush=True)
    result = StructureSearch(space, ev, INPUT, DEV, budget=space.declared_size(), log=log).run(shortlist=1)
    save(OUT / 'search.json', result)
    frozen = result['shortlist']
    save(OUT / 'frozen.json', dict(shortlist=frozen, input_sha=json.loads((INPUT/'complete.json').read_text())['sha256'],
                                   program=p.identity(), backend=FlashDrive.source_identity(),
                                   ledger_sha=hashlib.sha256((OUT/'search.json').read_bytes()).hexdigest()))
    q = qualify(ev, frozen, space.original(), INPUT, UNSEEN, alpha=0, log=log)
    save(OUT / 'qualification.json', q)
    print('DELIVERY', q['delivered']['theta'], flush=True)


def preflight():
    import torch
    from flashdrive_candidate_probe import import_official
    torch.set_num_threads(24)
    p = load_program(PROGRAM)
    b = FlashDrive()
    b.official = import_official(SOURCE)
    cls = b.official.flashdrive.resolve_model_class(MODEL)
    tokenizer = cls._build_tokenizer(None, cls.config_class.from_pretrained(MODEL))
    b.helper = b.official.load_helper(MODEL)
    b.processor = b.helper.get_processor(tokenizer)
    b.vision = [tokenizer.convert_tokens_to_ids(t) for t in ('<|vision_start|>', '<|vision_end|>')]
    rows = {}
    for i in [0] + DEV:
        req = p.request(p.frame(INPUT, i))
        values = []
        for b.slice_window in (False, True):
            b.first = i == 0
            values.append(b.prepare(req)['data']['tokenized_data'])
        a, c = values
        assert a.keys() == c.keys()
        rows[i] = all(a[k].dtype == c[k].dtype and torch.equal(a[k], c[k]) for k in a)
        assert rows[i], i
    save(OUT / 'preflight.json', rows)
    print('EXACT PROCESSOR', len(rows), flush=True)


def delivery():
    from overdrive.cli import main
    work = OUT / 'released_cli'
    artifact = work / 'delivery.json'
    main(['optimize', str(PROGRAM), '--backend', 'flashdrive-released',
          '--dev', str(INPUT), '--dev-frames', '15', '--unseen', str(OUT / 'second_clip'),
          '--unseen-frames', '19', '--queries', '2', '--shortlist', '1', '--alpha', '0',
          '--period', '500', '--age-budget', '1000', '--plan-frames', '12',
          '--workdir', str(work), '--out', str(artifact)])
    main(['serve', str(artifact), '--stream', str(OUT / 'second_clip'),
          '--frames', '19', '--out', str(work / 'serve')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'search', 'delivery'])
    args = parser.parse_args()
    setup()
    if args.mode == 'preflight':
        preflight()
    elif args.mode == 'search':
        search()
    else:
        delivery()
