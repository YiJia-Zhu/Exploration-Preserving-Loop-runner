"""On-policy full-depth RLTT on the local single-GPU verl stack."""

import fcntl
from functools import partial
import gc
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time
from types import MethodType

import torch
import torch.distributed as dist
from verl.trainer.config import CheckpointConfig
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from ep_loop.config import assets_status, student_budget
from ep_loop.cpu_runtime import configure_cpu_threads
from ep_loop.data import canonical_hash, prepare_training_records, sample_rollout_indices
from ep_loop.inference import verify_integer_response
from ep_loop.observability import RunLogger, append_jsonl, write_json
from ep_loop.ouro import OuroBackend, load_ouro
from ep_loop.reproducibility import rank_seed, seed_everything
from ep_loop.rltt import (check_reward_targets, group_advantages, response_loss, sampled_log_probs,
                          validate_rltt_config)

from .checkpoints import checkpoint_due
from .verl_training import collect_samples, restore_update, save_update

ROOT = Path(__file__).resolve().parents[2]


def rltt_forward(model, inputs, labels, advantage, ref_log_probs, *,
                 loops, precision, temperature, chunk_size, checkpoint_readout):
    backend = OuroBackend(model, precision)
    trace = backend.response_trace(inputs, loops, inputs.size(1) - labels.numel())
    log_probs = torch.stack([sampled_log_probs(backend, states, labels, temperature,
                                               chunk_size, checkpoint_readout) for states in trace.states])
    return response_loss(log_probs, trace.gates, advantage, ref_log_probs)


class OuroRLTTEngine(FSDPEngine):
    def __init__(self, *args, config):
        self.rltt_config = config
        super().__init__(*args)

    def _build_module(self):
        model = super()._build_module()
        config = self.rltt_config
        opt, impl = config['optimization'], config['implementation']
        model.model.early_exit_gate.requires_grad_(True)
        model.config.ep_loop_student_policy = 'ragged'
        model.forward = MethodType(partial(
            rltt_forward, loops=student_budget(config),
            precision=opt.get('student_mixed_precision', opt['mixed_precision']),
            temperature=config['rollout']['temperature'], chunk_size=impl['readout_chunk_size'],
            checkpoint_readout=impl['checkpoint_readout'],
        ), model)
        return model


def score_samples(samples, tokenizer, config):
    loops = student_budget(config)
    results = []
    for record, sample, response in samples:
        tokens = response.token_ids
        if not tokens or response.exit_depths != [loops] * len(tokens):
            raise RuntimeError(f'RLTT requires a complete fixed-depth rollout for {record["id"]}/{sample}')
        text = tokenizer.decode(tokens)
        verdict = verify_integer_response(text, record['answer'], record['messages'])
        results.append(dict(id=record['id'], sample=sample, problem_sha256=record['problem_sha256'],
                            reward=float(verdict['correct']), finish_reason=response.finish_reason,
                            tokens=tokens, text=text, parsed_integer=verdict['parsed_integer']))
    return results


@torch.no_grad()
def reference_batch(samples, advantages, reference, config, device):
    batch = []
    loops = student_budget(config)
    chunk_size = config['implementation']['readout_chunk_size']
    temperature = config['rollout']['temperature']
    for (record, _, response), advantage in zip(samples, advantages.flatten(), strict=True):
        prompt, tokens = record['input_ids'], response.token_ids
        # Score the first generated token from the last prompt position.
        inputs = torch.tensor([prompt + tokens[:-1]], device=device)
        labels = torch.tensor(tokens, device=device)
        trace = reference.response_trace(inputs, loops, len(prompt) - 1)
        ref = sampled_log_probs(reference, trace.states[-1], labels, temperature, chunk_size)
        batch.append((inputs, labels, advantage, ref))
    return batch


def train_rltt_batch(engine, batch, beta, device):
    losses = torch.zeros(3, device=device)
    weight_sum = torch.zeros(4, device=device)
    with engine.train_mode():
        engine.optimizer_zero_grad()
        for inputs, labels, advantage, ref in batch:
            policy_loss, kl_loss, weights = engine.module(inputs, labels, advantage, ref)
            loss = (policy_loss + beta * kl_loss) / len(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite RLTT loss')
            loss.backward()
            losses += torch.stack((loss.detach() * len(batch), policy_loss.detach(), kl_loss.detach()))
            weight_sum += weights
        gradient_norm = float(engine.optimizer_step())
    if not math.isfinite(gradient_norm):
        raise FloatingPointError('Nonfinite RLTT gradient')
    loss, policy, kl = (losses / len(batch)).tolist()
    return dict(mean_response_loss=loss, policy_loss=policy, final_loop_kl=kl,
                mean_exit_pdf=(weight_sum / len(batch)).tolist(), gradient_norm=gradient_norm)


def train_updates(config, output, device, observer, resume):
    opt, rollout, impl = (config[key] for key in ('optimization', 'rollout', 'implementation'))
    loops = student_budget(config)
    model_dir = (ROOT / config['model']['path']).resolve()
    with observer.stage('model_load', echo=True, loops=loops):
        model = HFModelConfig(
            path=str(model_dir), trust_remote_code=True, use_remove_padding=False,
            enable_gradient_checkpointing=opt['gradient_checkpointing'],
            override_config=dict(attn_implementation='sdpa', model_config=dict(total_ut_steps=loops)),
        )
        engine = OuroRLTTEngine(
            model, FSDPEngineConfig(
                fsdp_size=1, model_dtype='fp32', use_orig_params=True, use_remove_padding=False,
                use_torch_compile=False, wrap_policy={'disable': True},
                mixed_precision=dict(param_dtype='fp32', reduce_dtype='fp32', buffer_dtype='fp32'),
            ), FSDPOptimizerConfig(
                lr=opt['learning_rate'], weight_decay=opt['weight_decay'], betas=tuple(opt['betas']),
                override_optimizer_config=dict(eps=opt['eps']), total_training_steps=opt['updates'],
                lr_warmup_steps=opt['warmup_steps'],
                clip_grad=float('inf') if opt['gradient_clip_norm'] is None else opt['gradient_clip_norm'],
            ), CheckpointConfig(), config=config,
        )
        engine.initialize()
        student = OuroBackend(engine.module, opt.get('student_mixed_precision', opt['mixed_precision']))
        reference, _ = load_ouro(model_dir, 'cpu', opt['mixed_precision'], gradient_checkpointing=False)
        reference.model.eval().requires_grad_(False)
    tokenizer = model.tokenizer
    with observer.stage('data_prepare', echo=True):
        records, report = prepare_training_records(config, tokenizer, ROOT, observer=observer)
        check_reward_targets(records)
        report['answer_hash'] = canonical_hash([record['answer'] for record in records])
        identity = canonical_hash([report['usable_prompt_hash'], report['answer_hash']])
    write_json(output / 'resolved_config.json', config)
    write_json(output / 'data_report.json', report)
    generator = torch.Generator(device=device).manual_seed(rank_seed(config['seed'], 0))
    data_rng = random.Random(config['seed'])
    completed = 0
    if resume:
        with observer.stage('checkpoint_restore', echo=True, checkpoint=str(resume)):
            completed = restore_update(engine, resume, output, config, identity, data_rng, generator)
    total = opt['updates']
    for update in range(completed, total):
        step = update + 1
        start = time.perf_counter()
        with observer.stage('update', echo=True, update=step, total_updates=total):
            prompts, per_prompt = rollout['prompts_per_batch'], rollout['responses_per_prompt']
            indices = sample_rollout_indices(None, len(records), prompts, start=update * prompts)
            engine.to('cpu')
            gc.collect()
            torch.cuda.empty_cache()
            samples = collect_samples(engine, student, None, config, records, indices, update,
                                      generator, output, observer)
            scored = score_samples(samples, tokenizer, config)
            rewards = torch.tensor([entry['reward'] for entry in scored], device=device).reshape(prompts, per_prompt)
            advantages = group_advantages(rewards)
            with observer.stage('reference_log_probs', echo=True, update=step, loops=loops):
                reference.model.to(device)
                batch = reference_batch(samples, advantages, reference, config, device)
                reference.model.to('cpu')
            with observer.stage('verl_train_batch', echo=True, update=step, responses=len(batch)):
                engine.to('cuda')
                row = train_rltt_batch(engine, batch, config['rltt']['kl_beta'], device)
            row.update(update=step, responses=len(scored), response_tokens=sum(len(s['tokens']) for s in scored),
                       mean_reward=rewards.mean().item(),
                       nonconstant_reward_groups=advantages.ne(0).any(dim=1).sum().item(),
                       learning_rate=engine.optimizer.param_groups[0]['lr'], seconds=time.perf_counter() - start)
            engine.lr_scheduler_step()
            model_due, resume_due = checkpoint_due(impl, step, total)
            if model_due or resume_due:
                with observer.stage('checkpoint_save', echo=True, update=step, export_model=model_due):
                    save_update(engine, output, config, step, identity, data_rng, generator, model_due)
            if impl.get('write_rollout_records', True):
                for entry, advantage in zip(scored, advantages.flatten().tolist(), strict=True):
                    entry.update(update=step, advantage=advantage, exit_threshold=1.0)
                    if not impl['write_rollout_text']:
                        entry.pop('text')
                    append_jsonl(output / 'rollouts_rank0.jsonl', entry)
            append_jsonl(output / 'metrics.jsonl', row)
            observer.event('update_metrics', echo=True, update=step, metrics=row)
    summary = dict(status='completed', completed_updates=total, configured_updates=total,
                   training_backend='verl', method='RLTT', data_report=report)
    write_json(output / 'summary.json', summary)
    return summary


def train(config, output, resume=None):
    config = validate_rltt_config(config)
    if not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('verl RLTT requires one CUDA rank')
    status = assets_status(config, ROOT)
    if not status['ready']:
        raise ValueError(f'Training assets are incomplete: {status}')
    configure_cpu_threads()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    seed_everything(config['seed'])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'run.lock').open('a') as lock, TemporaryDirectory(prefix='.dist-', dir=output) as rendezvous:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and ((output / 'metrics.jsonl').exists() or (output / 'checkpoints').exists()):
            raise FileExistsError('Choose a new output or resume the existing RLTT run')
        dist.init_process_group('nccl', init_method=(Path(rendezvous) / 'store').as_uri(),
                                rank=0, world_size=1, device_id=device)
        try:
            with RunLogger(output / 'events_rank0.jsonl', output / 'console_rank0.log', 'train') as observer:
                with observer.stage('training_run', echo=True, training_backend='verl', run_name=config['run_name']):
                    return train_updates(config, output, device, observer, resume)
        finally:
            dist.destroy_process_group()
