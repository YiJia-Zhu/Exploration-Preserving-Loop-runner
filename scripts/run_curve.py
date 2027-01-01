import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtcore.engine.worker_rpc import ServeWorkerClient
from rtcore.engine.dyn_rpc import DynWorkerClient
from rtcore.gpu_info import require_idle_gpus
from rtcore.seeds import sample_seed
from scripts.run_bench import select_gpus

GROUPS = ('mf3', 'm05', 'm50', 'm70', 'm90') + tuple(
    f'b{route}{val}' for route in ('n', 'r') for val in ('05', '40', '50', '70', '90'))
THINKING_BBH_GROUPS = tuple(
    f'b{route}{val:02d}' for route in ('n', 'r') for val in (5, 10, 15, 20, 25, 30, 40, 50, 70, 90))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(args):
    group = args.group
    math = group.startswith('m')
    fixed = group == 'mf3'
    native = group.startswith('bn')
    loops = 3 if fixed else 4
    tau = 1.0 if fixed else int(group[-2:]) / 100
    n, samples, cap = (500, 1, 8192) if math else (135, 4, 1024)
    dtype = 'float32' if math and not fixed else 'bfloat16'
    data = json.loads(args.inputs.read_bytes())
    questions = data['questions']
    assert digest(args.inputs) == args.sha256
    assert len(questions) == len({q['id'] for q in questions}) == n
    assert data['suite'] == group[0] and 0 <= args.start < args.end <= n
    thinking = math or getattr(args, 'bbh_thinking', False)
    model = ROOT / 'models' / ('Ouro-1.4B-Thinking' if thinking else 'Ouro-1.4B')
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    lock = (dest / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name, expected in data['model'].items():
        assert name == Path(name).name and digest(model/name) == expected, name
    settings = dict(group=group, start=args.start, end=args.end, input_sha256=args.sha256, cap=cap,
                    loops=loops, tau=None if fixed else tau, stop_on_repetition=math, dtype=dtype,
                    top_p=.7, temperature=1., samples=samples, seed=42, model=data['model'])
    config = dest / 'eval_cfg.json'
    if config.exists():
        assert settings == json.loads(config.read_text())
    else:
        config.write_text(json.dumps(settings, indent=2) + '\n')
    answers = dest / 'answers.jsonl'
    done = {}
    if answers.exists():
        with answers.open('rb+') as stream:
            start = 0
            for line in stream:
                if not line.endswith(b'\n'):
                    (dest / f'partial_{time.time_ns()}').write_bytes(line)
                    stream.truncate(start)
                    break
                row = json.loads(line)
                key = row['id'], row['sample']
                assert key not in done
                done[key] = row['seed']
                start += len(line)
    jobs = []
    for q in questions[args.start:args.end]:
        for i in range(samples):
            seed = sample_seed(42, q['fingerprint'], i)
            if (q['id'], i) in done:
                assert done[q['id'], i] == seed
                continue
            request = dict(input_ids=q['input_ids'], seed=seed, min_loops=loops if fixed else 1,
                           exit_threshold=tau, temperature=1., top_p=.7, max_new_tokens=cap,
                           stop_on_repetition=math)
            jobs.append((q, i, request))
    total = (args.end - args.start) * samples
    assert len(jobs) + len(done) == total
    if not jobs:
        return
    index, = select_gpus(args.gpu)
    gpu, = require_idle_gpus([index])
    context = 4096 if not math else 8192 + max(len(q['input_ids']) for q in questions)
    opts = dict(model=model, gpu=gpu['uuid'], loops=loops, max_model_len=context,
                log_path=dest/'eng.log', dtype=dtype)
    if fixed or native:
        actor = ServeWorkerClient(**opts, policy='native' if native else 'fixed', native_threshold=tau,
                          memory_fraction=.9, attention_backend='FLASHINFER',
                          python_bin=ROOT/'runtime_envs/vllm026/bin/python')
    else:
        small = math and gpu['memory_total_MiB'] < 30000
        actor = DynWorkerClient.from_release(**opts, max_num_batched_tokens=128 if small else 4096,
                                      prefill_chunk_size=128, kv_block_size=64,
                                      kv_cache_memory_bytes=44800 * 393216 if small else None)
    with actor, answers.open('a', buffering=1) as stream:
        runtime = actor.runtime
        assert runtime['weight_dtype'] == dtype and runtime['executed_loops'] == loops
        if fixed or native:
            assert runtime['vllm_version'].startswith('0.26.')
            assert runtime['native_readout' if native else 'native_fixed_student']
            assert runtime['native_threshold'] == (tau if native else None)
        else:
            assert runtime['kv_layout'] == 'last_exited' and runtime['kv_dtype'] == dtype
            assert runtime['kv_tokens'] >= ((context+63)//64)*64*4
        batch = 8 if not math else len(jobs)
        with (dest/'runtime.jsonl').open('a') as log:
            print(json.dumps(dict(runtime=runtime, gpu=gpu, started=time.time(), pending=len(jobs),
                                  batch=batch, slurm=os.environ.get('SLURM_JOB_ID'))), file=log)
        begin = time.monotonic()
        print(time.strftime('%FT%T'), group, 'ready', len(jobs), 'pending', flush=True)
        for offset in range(0, len(jobs), batch):
            chunk = jobs[offset:offset+batch]
            requests = [j[2] for j in chunk]
            output = (actor.iter_fixed_responses(requests) if fixed else
                      ((j, r) for j, r, _ in actor.iter_responses(requests)))
            for j, r in output:
                q, sample, req = chunk[j]
                t = r['token_ids']
                d = [loops]*len(t) if fixed else r['exit_depths']
                e = r['execution_depths'] if native else d
                assert len(d) == len(e) == len(t) and 0 < len(t) <= cap
                assert d[0] == loops and set(d) <= {1, 2, 3, 4}
                assert not native or set(e) == {4}
                cost = loops*len(q['input_ids']) + sum(e[1:])
                assert r.get('executed_token_loops', cost) == cost
                finish = r['finish_reason']
                assert finish in (('length', 'stop', 'repetition') if math else ('length', 'stop'))
                assert finish != 'length' or len(t) == cap
                key = q['id'], sample
                assert key not in done
                record = dict(id=q['id'], sample=sample, fingerprint=q['fingerprint'], seed=req['seed'],
                              token_ids=t, exit_depths=d, finish=finish, cost=cost,
                              prompt_tokens=len(q['input_ids']))
                if native:
                    record['execution_depths'] = e
                print(json.dumps(record, separators=(',', ':')), file=stream)
                done[key] = req['seed']
                if len(done) % 5 == 0 or len(done) == total:
                    print(group, len(done), 'of', total, round(time.monotonic()-begin, 1), 's', flush=True)
        assert len(done) == total


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True, choices=sorted(set(GROUPS + THINKING_BBH_GROUPS)))
    parser.add_argument('--bbh-thinking', action='store_true',
                        help='Use the Thinking checkpoint with the same frozen BBH prompts and sampling protocol.')
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--gpu')
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.group not in (THINKING_BBH_GROUPS if args.bbh_thinking else GROUPS):
        parser.error('Group does not match the chosen evaluation protocol')
    run(args)
