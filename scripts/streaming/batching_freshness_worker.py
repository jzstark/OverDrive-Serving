"""Experiment A: does batching consecutive frames help a single camera stream?

Impromptu on its released vLLM deployment (bf16, no template, no FP8), the same 33 new images and
upstream CPU canonicalizer as baseline_impromptu_worker.py. One process, one engine
(max_num_seqs = max k). For each period and batch size k, frames arrive at the period; the driver
waits until k frames are prepared, submits them in one generate call and publishes all k results
when the call returns. k = 1 is the released synchronous loop. Prefix and multimodal caches are
reset before every run, so no run reuses another run's images.

Reported per run: throughput (frames per second over the run), age at publication, interval between
results, age-budget coverage, and exact agreement with a batch-1 fresh-cache reference.
"""
import argparse, base64, io, json, os, select, subprocess, time
from pathlib import Path

PERIODS_MS = (500, 1500)
BATCHES = (1, 2, 4, 8)
BUDGETS_MS = (1000, 1500, 2000, 3000, 4000)
LATENCY_REPEATS = 3


def batched(feed, k):
    """Group the prepared-input feed into lists of k (the last group may be shorter)."""
    group = []
    for item in feed:
        group.append(item)
        if len(group) == k:
            yield group
            group = []
    if group:
        yield group


def run_stream(feed, k, generate, origin_ns, clock=time.monotonic_ns):
    """Serve the feed in batches of k; returns (rows, outputs) with one row per frame."""
    rows, outputs = [], []
    for group in batched(feed, k):
        prompts = [prompt for prompt, _, _ in group]
        begin = clock()
        values = generate(prompts)
        done = clock()
        for (_, prep, _), value in zip(group, values):
            rows.append(dict(**prep, batch=k, batch_size=len(group), model_start_ns=begin - origin_ns,
                             publish_ns=done - origin_ns, service_ns=done - begin, generated=True))
            outputs.append(value)
    return rows, outputs


def summarize(rows, period_ns, count, coverage):
    ages = [r['publish_ns'] - r['source_ns'] for r in rows]
    pubs = sorted({r['publish_ns'] for r in rows})
    gaps = [b - a for a, b in zip(pubs, pubs[1:])]
    span = rows[-1]['publish_ns'] - rows[0]['source_ns']
    return dict(frames=len(rows), throughput_fps=len(rows) / (span / 1e9),
                mean_age_ms=sum(ages) / len(ages) / 1e6, max_age_ms=max(ages) / 1e6,
                mean_interval_ms=(sum(gaps) / len(gaps) / 1e6) if gaps else None,
                drain_ms=rows[-1]['publish_ns'] / 1e6,
                coverage={str(b): coverage(rows, period_ns, count, b * 1_000_000) for b in BUDGETS_MS})


def main():
    from PIL import Image
    from baseline_preparation import prepared_inputs
    from flashdrive_phase_stream import coverage
    from run_structure_cpu import ROOT, save, sha

    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    frames = json.loads((ROOT / 'runs/streaming/interaction_20261103/impromptu_fresh_runtime/frames.json').read_text())['frames']
    lookup = {r['source_row_index']: r for r in json.loads((ROOT / 'evidence/impromptu_manifest.json').read_text())}
    records = [lookup[f['extras']['source_row_index']] for f in frames]
    for r in records:
        r['source_image'] = str(Path(os.environ['NUSCENES_ROOT']) / r['source_image'])
    assert len(records) == 33
    for r in records:
        assert sha(Path(r['source_image'])) == r['source_image_sha256']

    error_log = (a.out / 'prepare.log').open('w')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
    cpu = subprocess.Popen([os.environ['OVERDRIVE_PREP_PYTHON'],
                            str(ROOT / 'scripts/streaming/baseline_impromptu_prepare.py')],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error_log, text=True, env=env)

    def receive():
        if not select.select([cpu.stdout], [], [], 120)[0]:
            raise TimeoutError('CPU canonicalizer')
        line = cpu.stdout.readline()
        if not line:
            raise RuntimeError('CPU canonicalizer exited; see prepare.log')
        return json.loads(line)

    try:
        assert receive()['ready']
        import vllm
        from vllm import LLM, SamplingParams
        config = dict(model=os.environ['OVERDRIVE_IMPROMPTU_MODEL'], trust_remote_code=True, dtype='bfloat16', gpu_memory_utilization=.8,
                      max_model_len=4096, max_num_seqs=max(BATCHES), enforce_eager=False,
                      enable_prefix_caching=True, limit_mm_per_prompt={'image': 1})
        llm = LLM(**config)
        params = SamplingParams(temperature=0., max_tokens=256, skip_special_tokens=True)
        save(a.out / 'identity.json', dict(vllm=vllm.__version__, config=config, periods_ms=PERIODS_MS,
             batches=BATCHES, budgets_ms=BUDGETS_MS, worker_sha256=sha(Path(__file__)),
             inputs=[dict(source_image=r['source_image'], sha256=r['source_image_sha256']) for r in records]))

        def prepare(i):
            r = records[i]
            cpu.stdin.write(json.dumps(r) + '\n'); cpu.stdin.flush()
            c = receive()
            assert c['input_ids'] == r['input_ids'] and c['image_png_sha256'] == r['image_png_sha256']
            return dict(prompt_token_ids=c['input_ids'],
                        multi_modal_data={'image': Image.open(io.BytesIO(base64.b64decode(c['image']))).convert('RGB')})

        def generate(prompts):
            return [dict(tokens=list(o.outputs[0].token_ids), text=o.outputs[0].text)
                    for o in llm.generate(prompts, params, use_tqdm=False)]

        def reset():
            llm.reset_prefix_cache(); llm.llm_engine.reset_mm_cache()

        prepared = [prepare(i) for i in range(len(records))]
        generate(prepared[:max(BATCHES)]); reset()                       # warm all batch shapes
        reference = [generate([x])[0] for x in prepared]; reset()        # batch-1 fresh-cache reference
        save(a.out / 'reference.json', reference)

        latency = {}
        for k in BATCHES:                                               # isolated batch latency
            times = []
            for _ in range(LATENCY_REPEATS):
                reset(); begin = time.monotonic_ns(); generate(prepared[:k]); times.append((time.monotonic_ns() - begin) / 1e6)
            latency[str(k)] = dict(ms=times, median_ms=sorted(times)[len(times) // 2])
        reset()
        save(a.out / 'latency.json', latency)

        runs = []
        order = [(t, k) for t in PERIODS_MS for k in BATCHES]
        for t_ms, k in order:
            reset()
            period = t_ms * 1_000_000
            origin = time.monotonic_ns() + 50_000_000
            preps = []
            feed = prepared_inputs(list(range(len(records))), period, origin, prepare, False, preps)
            try:
                rows, outputs = run_stream(feed, k, generate, origin)
            finally:
                feed.close()
            exact = sum(x['tokens'] == y['tokens'] for x, y in zip(outputs, reference))
            summary = dict(period_ms=t_ms, batch=k, exact=exact, **summarize(rows, period, len(records), coverage))
            save(a.out / f'run_T{t_ms}_k{k}.json', dict(summary=summary, rows=rows, outputs=outputs, preparations=preps))
            runs.append(summary)
            print('BATCHING_RUN', json.dumps(summary), flush=True)
        save(a.out / 'result.json', dict(status='complete', latency=latency, runs=runs))
        print('BATCHING_COMPLETE', flush=True)
    finally:
        cpu.stdin.close()
        try:
            cpu.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cpu.terminate(); cpu.wait(timeout=10)
        error_log.close()


if __name__ == '__main__':
    main()
