import argparse
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from enum import Enum
import json
import sys
import time
import traceback

from rtcore.dup_guard import REPETITION_DETECTION, REPETITION_FINISH_REASON, has_repeating_suffix


class RepetitionFinishReason(str, Enum):
    REPETITION = REPETITION_FINISH_REASON
    BOUNDARY = 'boundary'


def question_boundary_width(tokens, tokenizer):

    if not tokens or ':' not in (tokenizer.id_to_token(tokens[-1]) or ''):
        return 0
    for width in range(1, min(3, len(tokens)) + 1):
        if '\nQ:' in tokenizer.decode(tokens[-width:], skip_special_tokens=False):
            return width
    return 0


def install_repetition_stop(scheduler, min_tokens_by_id, boundaries=None):
    record_token = scheduler._record_token

    def record_with_repetition(request, token, depth):
        if record_token(request, token, depth):
            return True
        tokens = request.generated_token_ids
        if boundaries and request.request_id in boundaries:
            width = question_boundary_width(tokens, boundaries[request.request_id])
            if width:
                request.finish_reason = RepetitionFinishReason.BOUNDARY
                return True
        if len(tokens) >= min_tokens_by_id[request.request_id] and has_repeating_suffix(tokens):

            request.finish_reason = RepetitionFinishReason.REPETITION
            return True
        return False

    scheduler._record_token = record_with_repetition


def install_prefix_replay(scheduler, prefixes):

    should_exit, record = scheduler._should_exit, scheduler._record_token

    def choose_depth(request):
        prefix = prefixes.get(request.request_id)
        i = len(request.generated_token_ids)
        if prefix and i < len(prefix["tokens"]):
            return request.loops_done >= prefix["depths"][i]
        return should_exit(request)

    def commit(request, token, depth):
        prefix = prefixes.get(request.request_id)
        i = len(request.generated_token_ids)
        if prefix and i < len(prefix["tokens"]):
            if depth != prefix["depths"][i] or request.input_token_tensor is not None:
                raise RuntimeError("Saved path disagrees with synchronous execution")
            token = prefix["tokens"][i]
        return record(request, token, depth)

    scheduler._should_exit = choose_depth
    scheduler._record_token = commit


def install_layer0_kv_refresh(engine):

    import torch
    from vllm_rlt.layers import apply_rotary_pos_emb

    runner = engine.model_runner
    model = engine.model
    cache = engine.cache_manager
    orig_finalize_many = runner.finalize_many

    @torch.no_grad()
    def finalize_many_with_l0_refresh(requests):
        orig_finalize_many(requests)
        if not requests or cache.layout != 'last_exited' or cache.max_loops <= 1:
            return
        d1_reqs = [r for r in requests if r.loops_done == 1]
        if not d1_reqs:
            return
        stream = runner.boundary_stream
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if stream is not None:
                for request in d1_reqs:
                    event = runner.events.get(request.request_id)
                    if event is not None:
                        stream.wait_event(event)
            h1 = torch.stack([r.hidden_state for r in d1_reqs], dim=0)
            pos = torch.tensor([r.position for r in d1_reqs], device=h1.device, dtype=torch.long)
            cos, sin = model.model.rotary_emb(h1, pos)
            layer0 = model.model.layers[0]
            x = layer0.input_layernorm(h1)
            attn = layer0.self_attn
            shape = (h1.shape[0], -1, attn.config.head_dim)
            k = attn.k_proj(x).view(shape)
            v = attn.v_proj(x).view(shape)
            _, k = apply_rotary_pos_emb(k, k, cos, sin)
            for idx, request in enumerate(d1_reqs):
                allocation = cache._get_allocation(request.request_id)
                logical_page, offset = divmod(request.position, cache.block_size)
                for depth in range(1, cache.max_loops):
                    dest = allocation.block_tables[cache._plane(depth)][logical_page]
                    cache.key_cache[dest, 0, offset].copy_(k[idx])
                    cache.value_cache[dest, 0, offset].copy_(v[idx])
            if stream is not None:
                done = torch.cuda.Event()
                done.record(stream)
                for request in d1_reqs:
                    runner.events[request.request_id] = done

    runner.finalize_many = finalize_many_with_l0_refresh


def execution_token_loops(output, params, prefill_loops):
    depths = output.exit_depths
    if (not depths or len(depths) != len(output.token_ids) or depths[0] != prefill_loops
            or any(not params.min_loops <= depth <= prefill_loops for depth in depths[1:])
            or (params.exit_threshold == 1.0 and any(depth != prefill_loops for depth in depths))):
        raise RuntimeError('vLLM-RLT returned an invalid prefill or decode exit depth')

    return prefill_loops * len(output.prompt_token_ids) + sum(depths[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--loops', required=True, type=int)
    parser.add_argument('--max-model-len', required=True, type=int)
    parser.add_argument('--max-num-seqs', type=int)
    parser.add_argument('--max-num-batched-tokens', type=int)
    parser.add_argument('--prefill-chunk-size', type=int)
    parser.add_argument('--kv-block-size', type=int)
    parser.add_argument('--kv-cache-memory-bytes', type=int)
    parser.add_argument('--entropy-limit', type=float)
    parser.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16')
    parser.add_argument('--attention-backend', default='triton')
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--async-scheduling', action='store_true')
    parser.add_argument('--enable-prefix-caching', action='store_true')
    parser.add_argument('--refresh-layer0-kv', action='store_true')
    parser.add_argument('--enable-preemption', action='store_true',
                        help='Grow KV allocations on demand and suspend requests to CPU under pressure')
    args = parser.parse_args()
    protocol = sys.stdout

    def emit(message):
        print(json.dumps(message), file=protocol, flush=True)

    engine = None
    try:
        with redirect_stdout(sys.stderr):
            from rtcore.cpu_env import configure_cpu_threads
            configure_cpu_threads()
            import torch
            import vllm_rlt
            from vllm_rlt import SamplingParams
            from vllm_rlt.config import CacheConfig, ExecutionConfig, ExitConfig, SchedulerConfig
            from vllm_rlt.engine.stage_engine import StageEngine
            from vllm_rlt.models import AutoModelForCausalLM, ModelConfig, resolve_model_config

            if args.dtype == 'float32':
                torch.set_float32_matmul_precision('highest')
            source, revision, values = resolve_model_config(args.model)

            if values.get('model_type') == 'ouro':
                for _k in [k for k in values if k.endswith('_student_policy') and values[k] == 'ragged']:
                    values.pop(_k)
            config = ModelConfig.from_dict(values)
            if config.model_type != 'ouro' or not 1 <= args.loops <= config.total_ut_steps:
                raise ValueError('vLLM-RLT evaluation requires Ouro and a supported prefill depth')
            if args.max_model_len > config.max_position_embeddings:
                raise ValueError('Evaluation exceeds the checkpoint context limit')


            config = replace(config, model_specific_config=replace(
                config.model_specific_config, total_ut_steps=args.loops))
            model = AutoModelForCausalLM.from_pretrained(
                source, revision=revision, model_config=config, device='cuda:0', dtype=getattr(torch, args.dtype))
            if args.entropy_limit is not None:
                from rtcore.engine.score_gate import EntropyExit
                if args.async_scheduling or args.loops != 4 or args.dtype != 'float32':
                    raise ValueError('Entropy readout expects synchronous FP32 with four loops')
                model.model.early_exit_gate = EntropyExit(model.lm_head, args.entropy_limit).eval()
            scheduler = SchedulerConfig(enable_preemption=args.enable_preemption, **{
                name: getattr(args, name)
                for name in ('max_num_seqs', 'max_num_batched_tokens', 'prefill_chunk_size')
                if getattr(args, name) is not None
            })
            cache_options = {} if args.kv_block_size is None else {'block_size': args.kv_block_size}
            if args.kv_cache_memory_bytes is not None:
                cache_options['kv_cache_memory_bytes'] = args.kv_cache_memory_bytes
            cache_config = CacheConfig(
                layout='last_exited', gpu_memory_utilization=0.9,
                incremental_allocation=args.enable_preemption,
                enable_prefix_caching=args.enable_prefix_caching, **cache_options)
            engine = StageEngine(
                model,
                cache_config=cache_config,
                scheduler_config=scheduler,
                attention_backend=args.attention_backend,
                exit_config=ExitConfig(mode='ouro_delayed' if args.async_scheduling else 'ouro'),
                execution_config=ExecutionConfig(cuda_graphs=not args.eager,
                    async_scheduling=args.async_scheduling, static_buffers=args.async_scheduling,
                    pad_to_power_of_two=args.async_scheduling),
            )
            min_tokens_by_id = {}
            boundaries = {}
            tokenizer = None
            install_repetition_stop(engine.scheduler, min_tokens_by_id, boundaries)
            prefixes = {}
            if not args.async_scheduling:
                install_prefix_replay(engine.scheduler, prefixes)
            if args.refresh_layer0_kv:
                install_layer0_kv_refresh(engine)
        effective = engine.scheduler.config
        runtime = dict(
            ready=True, executed_loops=args.loops, backend='vllm-rlt',
            module_path=vllm_rlt.__file__,
            weight_dtype=str(next(model.parameters()).dtype).removeprefix('torch.'),
            kv_dtype=str(engine.cache_manager.dtype).removeprefix('torch.'),
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            attention_backend=args.attention_backend, async_scheduling=args.async_scheduling,
            kv_layout=cache_config.layout, torch_version=torch.__version__, cuda_version=torch.version.cuda,
            gpu_memory_utilization=cache_config.gpu_memory_utilization,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            cuda_graphs=not args.eager,
            enable_prefix_caching=args.enable_prefix_caching,
            max_num_seqs=effective.max_num_seqs,
            max_num_batched_tokens=effective.max_num_batched_tokens,
            prefill_chunk_size=effective.prefill_chunk_size,
            kv_block_size=engine.cache_manager.block_size,
            kv_storage_depths=engine.cache_manager.storage_depths,
            kv_tokens=engine.cache_manager.num_blocks * engine.cache_manager.block_size,
            speculative_config=None,
            repetition_detection=REPETITION_DETECTION,
            refresh_layer0_kv=bool(args.refresh_layer0_kv),
        )
        if args.enable_preemption:
            runtime.update(incremental_allocation=engine.cache_manager.incremental_allocation,
                           enable_preemption=effective.enable_preemption)
        if args.entropy_limit is not None:
            runtime.update(entropy_limit=args.entropy_limit, entropy_units='nats',
                           exit_rule='first_entropy_leq', entropy_distribution='full_vocab')
        print(json.dumps(dict(event='dyn_srv_ready', **runtime)), file=sys.stderr, flush=True)
        emit(runtime)
        for line in sys.stdin:
            message = json.loads(line)
            if message['op'] == 'close':
                break
            if message['op'] != 'generate':
                raise ValueError(f"Unsupported operation {message['op']}")
            cached_before = engine.cache_manager.prefix_hits
            if args.enable_preemption:
                before = (engine.preemption.preemptions, engine.preemption.resumptions)
            start = time.perf_counter()
            first_token_times = {}
            params_by_id = {}
            min_tokens_by_id.clear()
            boundaries.clear()
            prefixes.clear()
            with redirect_stdout(sys.stderr):
                for index, request in enumerate(message['requests']):
                    if args.entropy_limit is not None and (
                            request.get('min_loops') != 1 or request.get('exit_threshold') != .5
                            or request.get('saved_prefix') is not None):
                        raise ValueError('Entropy readout requires binary hazards from the first decode loop')
                    if request.get('stop'):
                        if request['stop'] != ['\nQ:'] or args.async_scheduling:
                            raise ValueError('Only synchronous question boundaries are supported')
                        if tokenizer is None:
                            from pathlib import Path
                            from tokenizers import Tokenizer
                            tokenizer = Tokenizer.from_file(str(Path(args.model) / 'tokenizer.json'))
                        boundaries[str(index)] = tokenizer
                    prefix = request.get('saved_prefix')
                    if prefix is not None:
                        ids, depths = prefix["tokens"], prefix["depths"]
                        if (args.async_scheduling or not 0 < len(ids) == len(depths) < request['max_new_tokens']
                                or depths[0] != args.loops
                                or any(type(d) is not int or not request.get('min_loops', args.loops) <= d <= args.loops
                                       for d in depths)
                                or any(type(t) is not int or not 0 <= t < config.vocab_size for t in ids)):
                            raise ValueError("Invalid saved synchronous decode prefix")
                        prefixes[str(index)] = prefix
                    if len(request['input_ids']) + request['max_new_tokens'] > args.max_model_len:
                        raise ValueError('Request exceeds the evaluation context limit')
                    stop_options = {'ignore_eos': True} if request.get('ignore_eos') else {}
                    params = SamplingParams(
                        max_tokens=request['max_new_tokens'], temperature=request['temperature'],
                        top_p=request['top_p'], seed=request['seed'],
                        min_loops=request.get('min_loops', args.loops), max_loops=args.loops,
                        exit_threshold=request.get('exit_threshold', 1.0), **stop_options)
                    params_by_id[str(index)] = params

                    min_tokens_by_id[str(index)] = (request.get('min_new_tokens', 0)
                        if request.get('stop_on_repetition', True) else request['max_new_tokens'] + 1)
                    engine.add_request(str(index), request['input_ids'], params)
                while engine.has_unfinished_requests():
                    for output in engine.step():
                        elapsed = time.perf_counter() - start
                        if output.token_ids and output.request_id not in first_token_times:
                            first_token_times[output.request_id] = elapsed
                            print(json.dumps(dict(event='dyn_ttft', request_id=output.request_id,
                                                  seconds=elapsed)), file=sys.stderr, flush=True)
                        if not output.finished:
                            continue
                        ids = output.token_ids
                        saved = prefixes.get(output.request_id)
                        if saved:
                            size = len(saved['tokens'])
                            if (list(ids[:size]) != saved['tokens'] or
                                    list(output.exit_depths[:size]) != saved['depths']):
                                raise RuntimeError("Saved decode prefix changed")
                        token_loops = execution_token_loops(output, params_by_id[output.request_id], args.loops)
                        first_token = first_token_times.get(output.request_id)
                        timing = (dict(time_to_first_token_seconds=first_token,
                                       first_to_last_token_seconds=elapsed-first_token)
                                  if first_token is not None else {})
                        extra = {}
                        if output.request_id in boundaries:
                            extra['boundary_tokens'] = question_boundary_width(ids, tokenizer)
                        emit(dict(ok=True, index=int(output.request_id), seconds=elapsed,
                                  response=dict(token_ids=ids, exit_depths=output.exit_depths,
                                      finish_reason=output.finish_reason, request_timing=timing,
                                      executed_token_loops=token_loops, **extra)))
            prompt_tokens = sum(len(request['input_ids']) for request in message['requests'])
            scheduling = {}
            if args.enable_preemption:
                scheduling.update(preemptions=engine.preemption.preemptions - before[0],
                                  resumptions=engine.preemption.resumptions - before[1])
            print(json.dumps(dict(event='dyn_srv_done', seconds=time.perf_counter()-start,
                requests=len(message['requests']), prompt_tokens=prompt_tokens,
                cached_prompt_tokens=engine.cache_manager.prefix_hits-cached_before, **scheduling)),
                file=sys.stderr, flush=True)
            emit(dict(ok=True, done=True))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit(dict(ok=False, error_type=type(exc).__name__, error=str(exc)))
        raise
    finally:
        if engine is not None:
            with redirect_stdout(sys.stderr):
                engine.close()


if __name__ == '__main__':
    main()
