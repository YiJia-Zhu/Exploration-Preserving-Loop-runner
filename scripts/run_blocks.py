import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtcore.engine.worker_rpc import ServeWorkerClient
from rtcore.engine.dyn_rpc import DynWorkerClient
from rtcore.gpu_info import require_idle_gpus
from rtcore.dup_guard import REPETITION_DETECTION
from rtcore.seeds import sample_seed
from scripts.run_bench import file_digest, select_gpus


def validate(block):
    assert set(block) - {'refresh_layer0_kv', 'rlt_fp32', 'min_loops'} == {'hashes', 'mode', 'threshold', 'context', 'cap', 'slots', 'jobs'}
    mode, tau, cap = block['mode'], block['threshold'], block['cap']
    if 'rlt_fp32' in block:
        assert block['rlt_fp32'] is True and mode in ('r', 'f2', 'f4')
    if 'refresh_layer0_kv' in block:
        assert mode == 'r' and type(block['refresh_layer0_kv']) is bool
    if 'min_loops' in block:
        assert mode == 'r' and type(block['min_loops']) is int and 1 <= block['min_loops'] <= 4
    assert mode in ('f2', 'f3', 'f4', 'r', 'h', 'native') and cap in (1024, 8192, 16384)
    assert (block.get('rlt_fp32') and block['slots'] == 16) or block['slots'] in (3, 4, 6, 8) or (mode == 'f3' and block['slots'] == 12)
    if mode.startswith('f'):
        assert tau is None
    else:
        assert math.isfinite(tau) and tau >= 0 and (mode == 'h' or tau <= 1)
    assert {'config.json', 'tokenizer.json'} <= block['hashes'].keys()
    assert any(k.endswith('.safetensors') for k in block['hashes'])
    assert block['jobs'] and len({(q['id'], q['sample']) for q in block['jobs']}) == len(block['jobs'])
    for q in block['jobs']:
        assert set(q) == {'id', 'sample', 'fingerprint', 'input_ids'}
        assert type(q['id']) is int and q['sample'] in range(4)
        assert len(bytes.fromhex(q['fingerprint'])) == 32
        assert q['input_ids'] and all(type(i) is int and i >= 0 for i in q['input_ids'])
        assert len(q['input_ids']) + cap <= block['context']


def request(q, block):
    mode = block['mode']
    return dict(input_ids=q['input_ids'], seed=sample_seed(42, q['fingerprint'], q['sample']),
                max_new_tokens=block['cap'], temperature=1., top_p=.7, stop_on_repetition=True,
                min_loops=int(mode[1]) if mode.startswith('f') else block.get('min_loops', 1),
                exit_threshold=block['threshold'] if mode in ('r', 'native') else .5 if mode == 'h' else 1.)


def request_wave_size(block, memory_mib, pending):
    if block['mode'] == 'native':

        return min(16 if memory_mib < 30000 else 48, pending)


    if block.get('rlt_fp32') and memory_mib < 30000:
        return min(4, pending)
    if not block['mode'].startswith('f') and block['slots'] == 4:
        return min(12, pending)
    return pending


def recovered(path, jobs):
    seen = set()
    with path.open('a+b') as stream:
        stream.seek(0)
        for line in stream:
            if not line.endswith(b'\n'):
                (path.parent/f'partial_{time.time_ns()}').write_bytes(line)
                stream.truncate(stream.tell() - len(line))
                break
            r = json.loads(line)
            k = (r['id'], r['sample'])
            assert k not in seen and jobs[k]['seed'] == r['seed']
            seen.add(k)
    return seen


def run(args):
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    raw = args.inputs.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.sha256
    block = json.loads(raw)
    validate(block)
    model = args.model.resolve()
    for name, digest in block['hashes'].items():
        assert Path(name).name == name and file_digest(model/name) == digest, name
    assert {f.name for f in model.glob('*.safetensors')} == {
        k for k in block['hashes'] if k.endswith('.safetensors')}
    mode = block['mode']
    fixed = mode.startswith('f')
    loops = int(mode[1]) if fixed else 4
    fp32 = block.get('rlt_fp32', False)
    native = mode == 'native'
    official = native or (fixed and not fp32)
    dtype = 'bfloat16' if official else 'float32'
    settings = dict(input_sha256=args.sha256, mode=mode, loops=loops, dtype=dtype, cap=block['cap'],
                    model_hashes=block['hashes'], threshold=block['threshold'], context=block['context'],
                    slots=block['slots'], temperature=1., top_p=.7, seed=42, repetition=REPETITION_DETECTION)
    refresh = block.get('refresh_layer0_kv', False)
    if fp32:
        settings['rlt_fp32'] = True
    if refresh:
        settings['refresh_layer0_kv'] = True
    if 'min_loops' in block:
        settings['min_loops'] = block['min_loops']
    cfg = dest/'eval_cfg.json'
    if cfg.exists():
        assert json.loads(cfg.read_bytes()) == settings
    else:
        tmp = cfg.with_suffix('.tmp')
        tmp.write_text(json.dumps(settings, indent=2)+'\n')
        tmp.replace(cfg)
    jobs = {(q['id'], q['sample']): request(q, block) for q in block['jobs']}
    output = dest/'answers.jsonl'
    seen = recovered(output, jobs)
    todo = [k for k in jobs if k not in seen]
    if not todo:
        return
    index, = select_gpus(args.gpu)
    gpu, = require_idle_gpus([index])
    print(time.strftime('%FT%T'), 'pending', len(todo), flush=True)
    opts = dict(model=model, gpu=gpu['uuid'], log_path=dest/'actor.log', loops=loops,
                max_model_len=block['context'], dtype=dtype, max_num_seqs=block['slots'])
    if native:
        actor = ServeWorkerClient(**opts, policy='native', native_threshold=block['threshold'],
                          memory_fraction=.81 if gpu['memory_total_MiB'] < 30000 else .9,
                          attention_backend='FLASHINFER', python_bin=ROOT/'runtime_envs/vllm026/bin/python')
    elif official:
        actor = ServeWorkerClient(**opts, policy='fixed', memory_fraction=.9, attention_backend='FLASHINFER',
                          python_bin=ROOT/'runtime_envs/vllm026/bin/python')
    else:
        small = gpu['memory_total_MiB'] < 30000
        extra = dict(entropy_limit=block['threshold']) if mode == 'h' else {}

        budget = 128 if small else 4096
        if fp32:
            if small:
                opts['max_num_seqs'] = min(3, block['slots'])
            budget = 128 if small else 128 * block['slots']
        actor = DynWorkerClient.from_release(**opts, **extra, refresh_layer0_kv=refresh,
                                      max_num_batched_tokens=budget, enable_preemption=fp32,
                                      prefill_chunk_size=128, kv_block_size=64,
                                      kv_cache_memory_bytes=(40960 if fp32 else 44800) * 393216 if small else None)
    with actor, output.open('a', buffering=1) as stream:
        info = actor.runtime
        assert info['weight_dtype'] == dtype and info['executed_loops'] == loops
        if official:
            assert info['vllm_version'].startswith('0.26.')
            if native:
                assert info['native_readout'] and info['native_threshold'] == block['threshold']
            else:
                assert info['native_fixed_student']
        else:
            assert info['kv_layout'] == 'last_exited' and info['kv_dtype'] == dtype
            assert info.get('refresh_layer0_kv', False) is refresh
            assert info.get('entropy_limit') == (block['threshold'] if mode == 'h' else None)
            assert info['kv_tokens'] >= ((block['context']+63)//64)*64*info['kv_storage_depths']
        wave = request_wave_size(block, gpu['memory_total_MiB'], len(todo))
        with (dest/'runtime.jsonl').open('a') as log:
            print(json.dumps(dict(runtime=info, gpu=gpu, started=time.time(), pending=len(todo),
                                  wave_size=wave, slurm=os.environ.get('SLURM_JOB_ID'))), file=log)
        start = time.monotonic()
        for offset in range(0, len(todo), wave):
            keys = todo[offset:offset+wave]
            reqs = [jobs[k] for k in keys]
            results = (actor.iter_fixed_responses(reqs) if official and fixed else
                       ((j,r) for j,r,_ in actor.iter_responses(reqs)))
            for j, r in results:
                k, req = keys[j], reqs[j]
                t = r['token_ids']
                d = [loops]*len(t) if official and fixed else r['exit_depths']
                assert k not in seen and 0 < len(t) == len(d) <= block['cap']
                assert d[0] == loops and set(d) <= set(range(req['min_loops'], loops + 1))
                if fixed:
                    assert set(d) == {loops}
                executed = r['execution_depths'] if native else d
                if native:
                    assert executed == [4]*len(t)
                cost = loops*len(req['input_ids']) + sum(executed[1:])
                assert r.get('executed_token_loops', cost) == cost
                finish = r['finish_reason']
                assert finish in ('stop','length','repetition')
                assert finish != 'length' or len(t) == block['cap']
                row = dict(id=k[0], sample=k[1], seed=req['seed'], prompt_tokens=len(req['input_ids']),
                           token_ids=t, exit_depths=d, finish=finish, cost=cost)
                if native:
                    row['execution_depths'] = executed
                print(json.dumps(row,separators=(',',':')),file=stream)
                seen.add(k)
                if len(seen)%10 == 0 or len(seen) == len(jobs):
                    print(time.strftime('%FT%T'),len(seen),'of',len(jobs),round(time.monotonic()-start,1),flush=True)
    assert seen == jobs.keys()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, type=Path)
    ap.add_argument('--inputs', required=True, type=Path)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--gpu')
    run(ap.parse_args())
