import json
import os
from pathlib import Path
import subprocess
import sys

from .worker_rpc import ServeWorkerClient


RELEASE = Path(os.environ.get('RT_RLT_RELEASE') or (Path(__file__).resolve().parents[2] / 'runtime_envs/rlt_release'))
RLT_COMMIT = 'c08b9d79834bb8b4ff283b15bae2c14c559f6b52'


RLT_DEFAULT_MAX_NUM_SEQS = 4
RLT_DEFAULT_MAX_NUM_BATCHED_TOKENS = 512
RLT_DEFAULT_PREFILL_CHUNK_SIZE = 128


def rlt_scheduler_defaults_for_model(model):

    layers = None
    try:
        config_path = Path(model) / 'config.json'
        with config_path.open(encoding='utf-8') as stream:
            layers = json.load(stream).get('num_hidden_layers')
    except (FileNotFoundError, OSError, TypeError, ValueError, json.JSONDecodeError):
        pass
    if layers == 24:
        return dict(max_num_seqs=8, max_num_batched_tokens=1024)
    return dict(max_num_seqs=RLT_DEFAULT_MAX_NUM_SEQS,
                max_num_batched_tokens=RLT_DEFAULT_MAX_NUM_BATCHED_TOKENS)


def default_rlt_scheduler_options(model=None):
    defaults = (rlt_scheduler_defaults_for_model(model) if model is not None else
                dict(max_num_seqs=RLT_DEFAULT_MAX_NUM_SEQS,
                     max_num_batched_tokens=RLT_DEFAULT_MAX_NUM_BATCHED_TOKENS))
    return dict(**defaults,
                prefill_chunk_size=RLT_DEFAULT_PREFILL_CHUNK_SIZE,
                enable_preemption=True)


def verified_release():
    python_bin = RELEASE / 'benchmark-venv/bin/python'
    checkout = RELEASE / 'vllm-rlt'
    version, source = json.loads(subprocess.check_output([str(python_bin), '-I', '-c',
        'import importlib.metadata as m, importlib.util as u, json; '
        'print(json.dumps([m.version("vllm-rlt"), u.find_spec("vllm_rlt").origin]))'], text=True))
    commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain', '--untracked-files=no'], text=True)
    if version != '0.2.0' or commit != RLT_COMMIT or dirty or not Path(source).resolve().is_relative_to(checkout.resolve()):
        raise RuntimeError('Expected the installed, unmodified RLT v0.2.0 release')
    return dict(version=version, commit=commit, source=source, python_bin=str(python_bin))


class DynWorkerClient(ServeWorkerClient):
    @classmethod
    def from_release(cls, model, gpu, log_path, **options):
        release = verified_release()
        actor = cls(model, gpu, log_path, python_bin=release['python_bin'], **options)
        source = actor.runtime.get('module_path')
        if not source or Path(source).resolve() != Path(release['source']).resolve():
            actor.close()
            raise RuntimeError('The running RLT worker imported a different module')
        actor.runtime.update(release)
        return actor

    def __init__(self, model, gpu, log_path, *, loops, max_model_len, eager=False,
                 max_num_seqs=None, max_num_batched_tokens=None, prefill_chunk_size=None,
                 attention_backend='triton', async_scheduling=False, prefix_caching=False,
                 python_bin=None, kv_block_size=None, dtype=None, kv_cache_memory_bytes=None,
                 entropy_limit=None, refresh_layer0_kv=False, enable_preemption=None):
        scheduler_defaults = rlt_scheduler_defaults_for_model(model)
        if max_num_seqs is None:
            max_num_seqs = scheduler_defaults['max_num_seqs']
        if max_num_batched_tokens is None:
            max_num_batched_tokens = scheduler_defaults['max_num_batched_tokens']
        if prefill_chunk_size is None:
            prefill_chunk_size = RLT_DEFAULT_PREFILL_CHUNK_SIZE
        if enable_preemption is None:
            enable_preemption = True
        checkout = Path(__file__).resolve().parents[2] / 'runtime_envs/rlt_src'
        if python_bin is None and not (checkout / 'vllm_rlt').is_dir():
            raise FileNotFoundError(f'Clone dyn-engine into {checkout}')
        command = [str(python_bin or sys.executable), '-u', '-m', 'rtcore.engine.dyn_srv',
                   '--model', str(model), '--loops', str(loops),
                   '--max-model-len', str(max_model_len),
                   '--attention-backend', attention_backend]
        for flag, value in (
            ('--max-num-seqs', max_num_seqs),
            ('--max-num-batched-tokens', max_num_batched_tokens),
            ('--prefill-chunk-size', prefill_chunk_size),
            ('--kv-block-size', kv_block_size),
            ('--kv-cache-memory-bytes', kv_cache_memory_bytes),
            ('--entropy-limit', entropy_limit),
            ('--dtype', dtype),
        ):
            if value is not None:
                command.extend([flag, str(value)])
        if eager:
            command.append('--eager')
        if async_scheduling:
            command.append('--async-scheduling')
        if prefix_caching:
            command.append('--enable-prefix-caching')
        if refresh_layer0_kv:
            command.append('--refresh-layer0-kv')
        if enable_preemption:
            command.append('--enable-preemption')
        self._start(command, gpu, log_path, python_paths=(checkout,) if python_bin is None else ())
        precision = {} if dtype is None else {'weight_dtype': dtype, 'kv_dtype': dtype}
        if enable_preemption:
            expected = dict(incremental_allocation=True, enable_preemption=True,
                            max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens)
            if any(v is not None and self.runtime.get(k) != v for k, v in expected.items()):
                self.close()
                raise RuntimeError('vLLM-RLT did not activate the requested dynamic scheduler')
        if dtype == 'float32':
            precision['float32_matmul_precision'] = 'highest'
        if any(self.runtime.get(key) != value for key, value in precision.items()):
            self.close()
            raise RuntimeError(f'vLLM-RLT did not start with the requested {dtype} precision')

    def iter_responses(self, requests):
        self.process.stdin.write(json.dumps(dict(op='generate', requests=requests)) + '\n')
        self.process.stdin.flush()
        seen = set()
        while True:
            message = self._read()
            if not message.get('ok'):
                raise RuntimeError(message)
            if message.get('done'):
                if len(seen) != len(requests):
                    raise RuntimeError('vLLM-RLT returned an incomplete batch')
                return
            index = message['index']
            if index in seen or not 0 <= index < len(requests):
                raise RuntimeError(f'Unexpected vLLM-RLT response index {index}')
            seen.add(index)
            yield index, message['response'], message['seconds']
