import os
from pathlib import Path
import time

import torch

from rtcore.cfg import student_budget, worker_dtype
from rtcore.gpu_info import record_gpu_memory
from rtcore.decode import GeneratedResponse
from rtcore.route_kv import resolve_step_tau
from rtcore.dup_guard import REPETITION_FINISH_REASON
from .dyn_rpc import RLT_DEFAULT_PREFILL_CHUNK_SIZE, default_rlt_scheduler_options, DynWorkerClient


def _rollout_scheduler_options(model=None):

    defaults = default_rlt_scheduler_options(model)
    value = os.environ.get('RT_DYN_SEQS', str(defaults['max_num_seqs']))
    if not value.isdecimal() or int(value) < 1:
        raise ValueError('RT_DYN_SEQS must be a positive integer')
    seqs = int(value)
    budget = defaults['max_num_batched_tokens'] if seqs == defaults['max_num_seqs'] else (
        RLT_DEFAULT_PREFILL_CHUNK_SIZE * seqs)
    return dict(max_num_seqs=seqs, max_num_batched_tokens=budget,
                prefill_chunk_size=RLT_DEFAULT_PREFILL_CHUNK_SIZE, enable_preemption=True)


def collect_dyn_rollouts(student, snapshot, config, records, update, generator, output, gpu, observer):
    rollout = config['rollout']
    loops = student_budget(config)
    samples = rollout['responses_per_prompt']
    cap = rollout['max_new_tokens']
    seeds = rollout.get('sample_seeds')
    if seeds is None:
        seeds = torch.randint(0, 2**63 - 1, (len(records) * samples,), generator=generator,
                              device=generator.device, dtype=torch.int64).tolist()
    else:
        seeds = seeds * len(records)

    jobs, requests = [], []
    for record in records:
        for sample in range(samples):
            threshold = resolve_step_tau(config['algorithm']['rad_tau'], config['seed'],
                                                  record['problem_sha256'], update, sample=sample)
            seed = seeds[len(jobs)]
            jobs.append((record['id'], sample, seed))
            requests.append(dict(input_ids=record['input_ids'], min_loops=1, exit_threshold=threshold,
                                 max_new_tokens=cap, temperature=rollout['temperature'],
                                 top_p=rollout['top_p'], seed=seed))
            if rollout.get('stop_at_question'):
                requests[-1]['stop'] = ['\nQ:']

    responses = [None] * len(jobs)
    with observer.stage('dyn_load', echo=True, update=update+1, weight_version=update):
        actor = DynWorkerClient.from_release(
            snapshot, gpu, Path(output) / 'dyn_gen.log', loops=loops,
            max_model_len=max(len(request['input_ids']) for request in requests) + cap,
            kv_block_size=64, dtype=worker_dtype(config),
            refresh_layer0_kv=bool(config['algorithm'].get('refresh_layer0_kv', False)),
            **_rollout_scheduler_options(snapshot))
    with actor:
        if actor.runtime['kv_layout'] != 'last_exited' or actor.runtime['executed_loops'] != loops:
            raise RuntimeError('Unexpected mode-m1 rollout KV layout or prefill depth')
        record_gpu_memory(observer, update+1, 'dyn_load', 'after')
        observer.event('dyn_rt', echo=True, update=update+1,
                       weight_version=update, runtime=actor.runtime)
        start = time.perf_counter()
        with observer.stage('dyn_batch', echo=True, update=update+1, requests=len(jobs),
                            weight_version=update):
            for index, result, seconds in actor.iter_responses(requests):
                tokens, depths = result['token_ids'], result['exit_depths']
                ident, sample, seed = jobs[index]
                finish = result['finish_reason']
                stop = finish == 'stop'
                boundary = result.get('boundary_tokens', 0)
                token_loops = len(requests[index]['input_ids']) * loops + sum(depths[1:])
                if (not 0 < len(tokens) == len(depths) <= cap or depths[0] != loops
                        or any(not 1 <= depth <= loops for depth in depths)
                        or finish not in {'length', 'stop', 'boundary', REPETITION_FINISH_REASON}
                        or (finish == 'boundary' and (not rollout.get('stop_at_question') or not boundary))
                        or not 0 <= boundary <= len(tokens)
                        or stop != (tokens[-1] in student.stop_token_ids)
                        or (finish == 'length' and len(tokens) != cap)
                        or result['executed_token_loops'] != token_loops):
                    raise RuntimeError(f'Invalid vLLM-RLT trajectory for {ident}/{sample}')
                response = GeneratedResponse(tokens, depths, stop, token_loops, seconds,
                                             execution_depths=depths, cache_policy='rlt_last_exited',
                                             finish_reason=finish, boundary_tokens=boundary)
                responses[index] = (ident, sample, response, seed)
                observer.event('dyn_item', update=update+1, id=ident, sample=sample,
                               weight_version=update, sampling_seed=seed,
                               exit_threshold=requests[index]['exit_threshold'], response_tokens=len(tokens))
        observer.event('dyn_batch_stat', echo=True, update=update+1, weight_version=update,
                       batch_seconds=time.perf_counter()-start, responses=len(responses),
                       response_tokens=sum(len(response.token_ids) for _, _, response, _ in responses))
    return responses
