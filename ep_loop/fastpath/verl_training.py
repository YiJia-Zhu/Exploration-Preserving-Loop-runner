"""Train Ouro fixed-distill and adaptive-distill with verl FSDP and external rollouts."""
from contextlib import nullcontext
import fcntl
from functools import partial
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import time
from types import MethodType

from tensordict import TensorDict
import torch
import torch.distributed as dist
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.utils.checkpoint import checkpoint
from verl.trainer.config import CheckpointConfig
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.workers.config import DistillationLossConfig, FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from ep_loop.checkpointing import copy_resume_metrics, validate_resume_config
from ep_loop.config import assets_status, student_budget, validate_training_config
from ep_loop.cpu_runtime import configure_cpu_threads
from ep_loop.data import SEQUENTIAL_PROMPT_SAMPLING, canonical_hash, prepare_training_records, sample_rollout_indices
from ep_loop.observability import RunLogger, append_jsonl, write_json
from ep_loop.ouro import OuroBackend, load_ouro
from ep_loop.ragged import replay_trace, select_training_threshold
from ep_loop.reproducibility import rank_seed, seed_everything
from ep_loop.repetition import REPETITION_FINISH_REASON, first_repetition_start

from .checkpoints import checkpoint_due
from .rlt_rollout import generate_rollout_batch
from .rollout import RolloutBatcher

ROOT = Path(__file__).resolve().parents[2]


def select_training_prefixes(generated, mask_repetitive_suffix):
    samples, lengths, repetition_starts = [], [], {}
    for item in generated:
        record, sample, response = item
        length = len(response.token_ids)
        start = first_repetition_start(response.token_ids) if mask_repetitive_suffix else None
        if start is not None:
            length = start
            repetition_starts[record['id'], sample] = start
        if length:
            samples.append(item)
            lengths.append(length)
    return samples, lengths, repetition_starts


@torch.no_grad()
def build_batch(samples, teacher, loops, ragged, *, response_lengths=None, teacher_steering_weight=0.0):
    """Store one set of predictor positions and dense teacher states per response."""
    predictors, targets, depths = [], [], []
    if response_lengths is None:
        response_lengths = [len(response.token_ids) for _, _, response in samples]
    for (record, _, response), length in zip(samples, response_lengths, strict=True):
        prompt, tokens = record['input_ids'], response.token_ids
        if not prompt or not 0 < length <= len(tokens):
            raise ValueError('OPD requires a nonempty prompt and a valid response prefix')
        # Causal prediction at the last prompt token scores the first response token.
        ids = torch.tensor(prompt + tokens[:length - 1])
        trace = teacher.response_trace(ids[None].to(teacher.device), loops, len(prompt) - 1)
        predictors.append(ids)
        target = trace.states[-1]
        if teacher_steering_weight:
            # Both states already include the final norm. The shared linear head
            # maps this state blend to the same extrapolation in logit space.
            target = target.float()
            target = torch.add(target, target - trace.states[0].float(), alpha=teacher_steering_weight)
        targets.append(target.cpu())
        if ragged:
            depths.append(torch.tensor(response.exit_depths[:length]))

    lengths = torch.tensor([len(states) for states in targets])
    batch = TensorDict({
        'input_ids': torch.nested.as_nested_tensor(predictors, layout=torch.jagged),
        'teacher_states': torch.nested.as_nested_tensor(targets, layout=torch.jagged),
        'loss_mask': torch.arange(lengths.max()) < lengths[:, None],
    }, batch_size=[len(samples)])
    if ragged:
        batch['exit_depths'] = torch.nested.as_nested_tensor(depths, layout=torch.jagged)
    tu.assign_non_tensor(batch, use_dynamic_bsz=False, micro_batch_size_per_gpu=1,
                         opd_response_count=len(samples))
    return batch


def readout_chunks(readout, student_states, teacher_states, chunk_size, checkpoint_readout):
    if checkpoint_readout:
        readout = partial(checkpoint, readout, use_reentrant=False)
    chunks = zip(student_states.split(chunk_size), teacher_states.split(chunk_size), strict=True)
    return [readout(predictors, targets) for predictors, targets in chunks]


def reverse_kl(student, teacher_readout, student_states, teacher_states, chunk_size, checkpoint_readout,
               *, forward_kl_weight=0.0):
    def token_kl(predictors, targets):
        log_p = student.head(predictors).log_softmax(-1)
        with torch.no_grad():
            log_q = teacher_readout(targets).log_softmax(-1)
        log_ratio = log_p - log_q
        reverse = (log_p.exp() * log_ratio).sum(-1)
        if forward_kl_weight:
            forward = -(log_q.exp() * log_ratio).sum(-1)
            return torch.lerp(reverse, forward, forward_kl_weight)
        return reverse

    return torch.cat(readout_chunks(token_kl, student_states, teacher_states, chunk_size, checkpoint_readout))


def student_topk_reverse_kl(student, teacher_readout, student_states, teacher_states, chunk_size,
                           checkpoint_readout, *, top_k, policy_config):
    """Rethinking OPD's only_stu/student_p gradient for one optimizer step per rollout batch."""
    def token_log_probs(predictors, targets):
        student_logits = student.head(predictors)
        values, ids = student_logits.topk(top_k, dim=-1)
        log_p = values - student_logits.logsumexp(-1, keepdim=True)
        with torch.no_grad():
            teacher_logits = teacher_readout(targets)
            log_q = teacher_logits.gather(-1, ids) - teacher_logits.logsumexp(-1, keepdim=True)
        return log_p, log_q

    pairs = readout_chunks(token_log_probs, student_states, teacher_states, chunk_size, checkpoint_readout)
    student_chunks, teacher_chunks = zip(*pairs, strict=True)
    log_p, log_q = torch.cat(student_chunks), torch.cat(teacher_chunks)
    # The rollout batch is updated once. The replay at its initial weights supplies the old policy.
    old_log_p = log_p.detach()
    advantages = -kl_penalty(old_log_p, log_q, 'k1') * old_log_p.softmax(-1)
    # Rows are response positions and columns are candidates. Sum candidates, then average positions.
    loss, _ = compute_policy_loss_vanilla(
        old_log_prob=old_log_p, log_prob=log_p, advantages=advantages,
        response_mask=torch.ones_like(log_p, dtype=torch.bool), loss_agg_mode='seq-mean-token-sum',
        config=policy_config,
    )
    return loss


def distillation_forward(model, input_ids, teacher_states, exit_depths, readout, *, loops, precision, detach_reused):
    student = OuroBackend(model, precision)
    first = input_ids.shape[1] - len(teacher_states)
    if exit_depths is None:
        trace = student.response_trace(input_ids, loops, first)
    else:
        trace = replay_trace(student, input_ids, loops, first, exit_depths, detach_reused=detach_reused)
    return readout(student, trace.states[-1], teacher_states)


class OuroDistillationEngine(FSDPEngine):
    """Use verl microbatching and updates with an Ouro-specific loss forward."""

    def __init__(self, *args, config):
        self.opd_config = config
        super().__init__(*args)

    def _build_module(self):
        model = super()._build_module()
        algorithm = self.opd_config['algorithm']
        opt = self.opd_config['optimization']
        if algorithm['student_policy'] == 'ragged':
            model.model.early_exit_gate.requires_grad_(False)
            model.config.ep_loop_student_policy = 'ragged'
        model.forward = MethodType(partial(
            distillation_forward, loops=student_budget(self.opd_config),
            precision=opt.get('student_mixed_precision', opt['mixed_precision']),
            detach_reused=algorithm.get('rad_detach_reused_kv', False),
        ), model)
        return model

    def forward_step(self, micro_batch, loss_function, forward_only):
        if len(micro_batch) != 1:
            raise ValueError('OPD trains one unpadded response per microbatch')
        batch = micro_batch.to(next(self.module.parameters()).device)
        input_ids = batch['input_ids'].values()[None]
        depths = batch['exit_depths'].values() if 'exit_depths' in batch else None
        long_ragged_replay = depths is not None and input_ids.is_cuda and input_ids.size(1) > 16_384
        # Long replay keeps several rounds of KV for backward. Offload saved
        # tensors without changing the precision or cutting the reused KV gradient.
        with torch.autograd.graph.save_on_cpu(pin_memory=True) if long_ragged_replay else nullcontext():
            response_loss = self.module(input_ids, batch['teacher_states'].values(), depths, loss_function)
        # Each retained response contributes equally after averaging its tokens.
        loss = response_loss.mean() / tu.get(micro_batch, 'opd_response_count')
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite OPD loss')
        return loss, {'loss': loss.detach().item(), 'metrics': {}}


def save_update(engine, output, config, update, data_identity, data_rng, generator, export_model):
    folder = output / 'checkpoints' / f'update_{update:06d}'
    # Jobs sharing a nearly full volume can serialize temporary checkpoint writes.
    lock_path = os.environ.get('EP_LOOP_CHECKPOINT_WRITE_LOCK')
    with (Path(lock_path).open('a') if lock_path else nullcontext()) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if folder.exists():
            raise FileExistsError(folder)
        folder.parent.mkdir(exist_ok=True)
        contents = ['model', 'optimizer', 'extra']
        if export_model:
            contents.append('hf_model')
        engine.checkpoint_manager.checkpoint_save_contents = contents
        with TemporaryDirectory(prefix=f'.{folder.name}-', dir=folder.parent) as temporary:
            pending = Path(temporary) / 'checkpoint'
            engine.save_checkpoint(str(pending), global_step=update)
            state = dict(data_rng=data_rng.getstate(), rollout_rng=generator.get_state())
            if engine.scaler is not None:
                state['loss_scaler'] = engine.scaler.state_dict()
            torch.save(state, pending / 'sampling_state.pt')
            write_json(pending / 'run_config.json', config)
            write_json(pending / 'checkpoint.complete.json', dict(
                completed_updates=update, world_size=1, resumable=True, training_backend='verl',
                config_hash=canonical_hash(config), data_identity=data_identity, exported_model=export_model,
            ))
            latest = Path(temporary) / 'latest'
            latest.symlink_to(folder.name, target_is_directory=True)
            pending.rename(folder)
            latest.replace(folder.parent / 'latest')
        for previous in folder.parent.glob('update_*'):
            marker = previous / 'checkpoint.complete.json'
            if previous != folder and not previous.is_symlink() and marker.is_file():
                info = json.loads(marker.read_text())
                if info.get('training_backend') == 'verl' and info['completed_updates'] < update and not info['exported_model']:
                    shutil.rmtree(previous)


def restore_update(engine, resume, output, config, data_identity, data_rng, generator, *, allow_fixed_tau_change=False):
    resume = Path(resume)
    marker = json.loads((resume / 'checkpoint.complete.json').read_text())
    saved = json.loads((resume / 'run_config.json').read_text())
    if (marker.get('training_backend') != 'verl' or not marker['resumable'] or marker['world_size'] != 1
            or marker['config_hash'] != canonical_hash(saved) or marker['data_identity'] != data_identity):
        raise ValueError('Resume needs a complete matching single-GPU verl checkpoint')
    completed = marker['completed_updates']
    validate_resume_config(saved, config, completed, allow_fixed_tau_change=allow_fixed_tau_change)
    metrics = output / 'metrics.jsonl'
    if metrics.exists() and any(json.loads(line)['update'] > completed for line in metrics.read_text().splitlines()):
        raise ValueError('Run log is newer than the requested checkpoint')
    engine.load_checkpoint(str(resume), del_local_after_load=False)
    state = torch.load(resume / 'sampling_state.pt', map_location='cpu', weights_only=True)
    data_rng.setstate(state['data_rng'])
    generator.set_state(state['rollout_rng'])
    if engine.scaler is not None:
        engine.scaler.load_state_dict(state['loss_scaler'])
    copy_resume_metrics(resume, output, completed)
    return completed


def train(config, output, device_name, resume=None, stop_after_updates=None, *, allow_fixed_tau_change=False):
    resume = Path(resume).resolve() if resume is not None else None
    config = validate_training_config(config, resume=resume)
    if device_name == 'cpu' or not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('verl OPD requires one CUDA rank')
    status = assets_status(config, ROOT)
    if not status['ready']:
        raise ValueError(f'Training assets are incomplete: {status}')

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
    configure_cpu_threads()
    seed_everything(config['seed'])
    with (output / 'run.lock').open('a') as lock, TemporaryDirectory(prefix='.dist-', dir=output) as rendezvous:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and ((output / 'metrics.jsonl').exists() or (output / 'checkpoints').exists()):
            raise FileExistsError('Choose a new output or resume the existing verl run')
        dist.init_process_group('nccl', init_method=(Path(rendezvous) / 'store').as_uri(),
                                rank=0, world_size=1, device_id=device)
        try:
            with RunLogger(output / 'events_rank0.jsonl', output / 'console_rank0.log', 'train', 0) as observer:
                with observer.stage('training_run', echo=True, training_backend='verl', run_name=config['run_name']):
                    return train_updates(config, output, device, observer, resume, stop_after_updates,
                                         allow_fixed_tau_change=allow_fixed_tau_change)
        finally:
            dist.destroy_process_group()


def collect_samples(engine, student, batcher, config, records, indices, update, generator, output, observer):
    count = config['rollout']['responses_per_prompt']
    pairs = [(records[index], sample) for index in indices for sample in range(count)]
    if batcher is not None:
        batcher.prepare(records, indices, 0, 1, update, generator)
        return [(record, sample, batcher.pop(dict(id=record['id'], sample=sample))) for record, sample in pairs]

    selected = [records[index] for index in indices]
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    with TemporaryDirectory(prefix='.rlt_weights-', dir=output) as snapshot:
        with observer.stage('inference_weights_save', echo=True, update=update+1, weight_version=update):
            engine.module.module.save_pretrained(snapshot, state_dict=engine.module.state_dict())
        responses = generate_rollout_batch(student, snapshot, config, selected, update, generator, output, gpu, observer)
    samples = []
    for (record, sample), (ident, index, response, _) in zip(pairs, responses, strict=True):
        if (record['id'], sample) != (ident, index):
            raise RuntimeError('adaptive-distill rollout order mismatch')
        samples.append((record, sample, response))
    return samples


def train_updates(config, output, device, observer, resume, stop_after_updates, *, allow_fixed_tau_change=False):
    opt, algorithm, rollout, implementation = (config[k] for k in ('optimization', 'algorithm', 'rollout', 'implementation'))
    ragged = algorithm['student_policy'] == 'ragged'
    mask_repetitive_suffix = rollout['mask_repetitive_suffix']
    distillation = config.get('distillation', {})
    student_top_k = distillation.get('student_top_k', 0)
    teacher_steering_weight = distillation.get('teacher_steering_weight', 0.0)
    forward_kl_weight = distillation.get('forward_kl_weight', 0.0)
    student_loops, teacher_loops = student_budget(config), algorithm['teacher_max_loops']
    teacher_precision = opt['mixed_precision']
    student_precision = opt.get('student_mixed_precision', teacher_precision)
    clip_grad = opt.get('gradient_clip_norm')
    model_dir = (ROOT / config['model']['path']).resolve()
    with observer.stage('model_load', echo=True, student_loops=student_loops, teacher_loops=teacher_loops,
                        student_mixed_precision=student_precision, teacher_mixed_precision=teacher_precision):
        model = HFModelConfig(
            path=str(model_dir), trust_remote_code=True, use_remove_padding=False,
            enable_gradient_checkpointing=opt['gradient_checkpointing'],
            override_config=dict(attn_implementation='sdpa', model_config=dict(total_ut_steps=student_loops)),
        )
        engine = OuroDistillationEngine(
            model, FSDPEngineConfig(
                fsdp_size=1, model_dtype='fp32', use_orig_params=True,
                use_remove_padding=False, use_torch_compile=False,
                # Ragged replay calls each Ouro layer's forward to pass its explicit KV.
                wrap_policy={'disable': True} if ragged else {},
                mixed_precision=dict(param_dtype='fp32', reduce_dtype='fp32', buffer_dtype='fp32'),
            ), FSDPOptimizerConfig(
                lr=opt['learning_rate'], weight_decay=opt['weight_decay'], betas=tuple(opt['betas']),
                override_optimizer_config=dict(eps=opt['eps']), total_training_steps=opt['updates'],
                lr_warmup_steps=opt['warmup_steps'], clip_grad=float('inf') if clip_grad is None else clip_grad,
            ), CheckpointConfig(), config=config,
        )
        engine.initialize()
        if student_precision == 'fp16':
            # verl also uses this scaler when FSDP casts parameters to FP16.
            # Here autocast is local to Ouro, with FP32 FSDP parameters.
            engine.scaler = ShardedGradScaler(growth_interval=400)
        student = OuroBackend(engine.module, student_precision)
        teacher, _ = load_ouro(model_dir, 'cpu', teacher_precision, gradient_checkpointing=False)
        teacher.model.eval().requires_grad_(False)
    tokenizer = model.tokenizer
    with observer.stage('data_prepare', echo=True):
        records, report = prepare_training_records(config, tokenizer, ROOT, observer=observer)
    write_json(output / 'resolved_config.json', config)
    write_json(output / 'data_report.json', report)
    data_identity = report['usable_prompt_hash']
    seed_everything(rank_seed(config['seed'], 0))
    data_rng = random.Random(config['seed'])
    generator = torch.Generator(device=device).manual_seed(rank_seed(config['seed'], 0))
    completed = 0
    if resume:
        with observer.stage('checkpoint_restore', echo=True, checkpoint=str(resume),
                            allow_fixed_tau_change=allow_fixed_tau_change):
            completed = restore_update(engine, resume, output, config, data_identity, data_rng, generator,
                                       allow_fixed_tau_change=allow_fixed_tau_change)
            observer.event('checkpoint_restored', echo=True, completed_updates=completed)
    final_update = min(opt['updates'], stop_after_updates) if stop_after_updates else opt['updates']
    prompts_per_batch = rollout['prompts_per_batch']
    sequential = report['prompt_sampling'] == SEQUENTIAL_PROMPT_SAMPLING
    batcher = None if ragged else RolloutBatcher(student, config, output, 0, observer)
    teacher_head = teacher.model.lm_head
    readout_loss = partial(reverse_kl, forward_kl_weight=forward_kl_weight)
    if student_top_k:
        readout_loss = partial(student_topk_reverse_kl, top_k=student_top_k, policy_config=DistillationLossConfig(
            loss_mode='k1', use_task_rewards=False, use_policy_gradient=True,
        ))

    def readout(student, states, targets):
        return readout_loss(student, teacher.head, states, targets, implementation['readout_chunk_size'],
                            implementation['checkpoint_readout'])

    begin = time.perf_counter()
    try:
        for rollout_batch in range(completed + 1, final_update + 1):
            update = completed
            step = update + 1
            start = time.perf_counter()
            with observer.stage('update', echo=True, update=step, total_updates=opt['updates'],
                                rollout_batch=rollout_batch):
                indices = sample_rollout_indices(data_rng, len(records), prompts_per_batch,
                                                 start=update * prompts_per_batch if sequential else None)
                with observer.stage('training_state_offload', update=step):
                    engine.to('cpu')
                    gc.collect()
                    torch.cuda.empty_cache()
                    observer.event('training_state_offloaded', update=step,
                                   hf_cuda_allocated_bytes=torch.cuda.memory_allocated(device))
                generated = collect_samples(engine, student, batcher, config, records, indices, update,
                                            generator, output, observer)
                samples, loss_lengths, repetition_starts = select_training_prefixes(generated, mask_repetitive_suffix)
                loss_tokens = sum(loss_lengths)
                if mask_repetitive_suffix:
                    masked_tokens = sum(len(response.token_ids) for _, _, response in generated) - loss_tokens
                    observer.event('rollout_repetition_mask', echo=True, update=step, rollout_batch=rollout_batch,
                                   generated_responses=len(generated), kept_responses=len(samples),
                                   masked_responses=len(repetition_starts), masked_tokens=masked_tokens,
                                   dropped_samples=sorted(key for key, start in repetition_starts.items() if start == 0))
                if not samples:
                    observer.event('update_skipped', echo=True, update=step, rollout_batch=rollout_batch,
                                   reason='no_rollout_tokens_after_repetition_mask')
                    continue
                with observer.stage('teacher_forward_batch', echo=True, update=step, teacher_loops=teacher_loops):
                    teacher.model.to(device)
                    batch = build_batch(samples, teacher, teacher_loops, ragged, response_lengths=loss_lengths,
                                        teacher_steering_weight=teacher_steering_weight)
                    teacher.model.to('cpu')
                    teacher_head.to(device)
                with observer.stage('verl_train_batch', echo=True, update=step, responses=len(samples)):
                    engine.to('cuda')
                    scaler = engine.scaler
                    with engine.train_mode():
                        for _ in range(16):
                            scale = scaler.get_scale() if scaler is not None else None
                            result = engine.train_batch(batch, readout)
                            gradient_norm = float(result['metrics']['grad_norm'])
                            if math.isfinite(gradient_norm):
                                break
                            # verl skipped the optimizer step. Retry the same
                            # trajectories and teacher states at the reduced scale.
                            if scaler is None or scaler.get_scale() >= scale:
                                raise FloatingPointError('Nonfinite OPD gradient norm')
                            observer.event('fp16_loss_scale_backoff', echo=True, update=step,
                                           previous_scale=scale, loss_scale=scaler.get_scale())
                        else:
                            raise FloatingPointError('Nonfinite OPD gradients after FP16 loss scale retries')
                    teacher_head.to('cpu')
                    loss = sum(result['loss'])
                    del result, batch
                row = dict(update=step, mean_response_loss=loss, gradient_norm=gradient_norm,
                           responses=len(samples),
                           response_tokens=sum(len(response.token_ids) for _, _, response in samples),
                           loss_tokens=loss_tokens,
                           truncated_responses=sum(response.finish_reason == 'length' for _, _, response in samples),
                           repetition_stopped_responses=sum(response.finish_reason == REPETITION_FINISH_REASON
                                                           for _, _, response in generated),
                           student_executed_loops=None if ragged else student_loops,
                           teacher_executed_loops=teacher_loops,
                           teacher_weight_version='initial', teacher_distribution='full_vocab',
                           learning_rate=engine.optimizer.param_groups[0]['lr'], seconds=time.perf_counter() - start)
                if student_top_k:
                    row.update(teacher_distribution='student_top_k', distillation_loss='reverse_kl_policy_gradient',
                               student_top_k=student_top_k)
                if mask_repetitive_suffix:
                    row.update(generated_responses=len(generated), repetition_masked_responses=len(repetition_starts),
                               repetition_masked_tokens=masked_tokens,
                               dropped_repetitive_responses=len(generated) - len(samples))
                if ragged:
                    depth_sum = sum(sum(response.exit_depths[1:]) for _, _, response in samples)
                    decode_tokens = row['response_tokens'] - len(samples)
                    row['mean_rollout_decode_depth'] = depth_sum / decode_tokens if decode_tokens else None
                engine.lr_scheduler_step()
                model_due, resume_due = checkpoint_due(implementation, step, final_update)
                if model_due or resume_due:
                    with observer.stage('checkpoint_save', echo=True, update=step, export_model=model_due):
                        save_update(engine, output, config, step, data_identity, data_rng, generator, model_due)
                if implementation.get('write_rollout_records', True):
                    for record, sample, response in generated:
                        entry = dict(
                            update=step, id=record['id'], sample=sample, problem_sha256=record['problem_sha256'],
                            tokens=response.token_ids, reached_eos=response.reached_eos, finish_reason=response.finish_reason,
                            text=tokenizer.decode(response.token_ids) if implementation['write_rollout_text'] else None,
                            student_exit_depths=response.exit_depths, executed_token_loops=response.executed_token_loops,
                        )
                        if ragged:
                            entry['exit_threshold'] = select_training_threshold(
                                algorithm['rad_tau'], config['seed'], record['problem_sha256'], update, sample=sample)
                        if mask_repetitive_suffix:
                            start = repetition_starts.get((record['id'], sample))
                            entry.update(repetition_start=start, dropped_for_repetition=start == 0,
                                         loss_tokens=len(response.token_ids) if start is None else start)
                        append_jsonl(output / 'rollouts_rank0.jsonl', entry)
                append_jsonl(output / 'metrics.jsonl', row)
                observer.event('update_metrics', echo=True, update=step, metrics=row)
                completed = step
    finally:
        if batcher is not None:
            batcher.close()
    status = 'completed' if completed == opt['updates'] else 'stopped_at_requested_update'
    if completed < final_update:
        status = 'rollout_batches_exhausted'
    summary = dict(status=status,
                   completed_updates=completed, configured_updates=opt['updates'], training_backend='verl',
                   rollout_backend=implementation['rollout_backend'], teacher_backend='hf',
                   data_report=report, seconds=time.perf_counter() - begin)
    write_json(output / 'summary.json', summary)
    return summary
