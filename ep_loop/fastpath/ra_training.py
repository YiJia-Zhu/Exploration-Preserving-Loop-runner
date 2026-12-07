"""Fine-tune Ouro with the alternating Ragged-aware language-model objective."""

import fcntl
from functools import partial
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

from ep_loop.config import assets_status, student_budget, student_rlt_dtype
from ep_loop.cpu_runtime import configure_cpu_threads
from ep_loop.data import canonical_hash, prepare_training_records, sample_rollout_indices
from ep_loop.observability import RunLogger, append_jsonl, write_json
from ep_loop.ouro import OuroBackend
from ep_loop.ragged_aware import (exit_probabilities, global_prior_kl, load_references,
                                  poisson_prior, sampled_ragged_states, token_ce, validate_ra_config)
from ep_loop.reproducibility import rank_seed, seed_everything

from .checkpoints import checkpoint_due
from .verl_training import restore_update, save_update

ROOT = Path(__file__).resolve().parents[2]


def ra_forward(model, inputs, labels, branch, draws=None, *, loops, precision, chunk_size, checkpoint_readout):
    backend = OuroBackend(model, precision)
    first = inputs.size(1) - labels.numel()
    if branch == 'ragged':
        states, depths = sampled_ragged_states(backend, inputs, loops, draws)
        ce = token_ce(backend, states[first:], labels, labels.new_ones(labels.shape),
                      chunk_size, checkpoint_readout)
        return ce, depths[first:]

    trace = backend.response_trace(inputs, loops, first)
    probabilities = exit_probabilities(trace.gates)
    totals = probabilities.sum(dim=1)
    if branch == 'prior':
        return totals
    ce = sum(token_ce(backend, states, labels, weights, chunk_size, checkpoint_readout)
             for states, weights in zip(trace.states, probabilities, strict=True))
    return ce, totals


class OuroRAEngine(FSDPEngine):
    def __init__(self, *args, config):
        self.ra_config = config
        super().__init__(*args)

    def _build_module(self):
        model = super()._build_module()
        impl = self.ra_config['implementation']
        model.model.early_exit_gate.requires_grad_(True)
        model.config.ep_loop_student_policy = 'ragged'
        precision = {'float32': 'none', 'bfloat16': 'bf16'}[student_rlt_dtype(self.ra_config)]
        model.forward = MethodType(partial(
            ra_forward, loops=student_budget(self.ra_config), precision=precision,
            chunk_size=impl['readout_chunk_size'], checkpoint_readout=impl['checkpoint_readout'],
        ), model)
        return model


def reference_batch(records, indices, references, tokenizer, rollout, device):
    batch = []
    vocab_size = len(tokenizer)
    for index in indices:
        row = records[index]
        for sample in range(rollout['responses_per_prompt']):
            saved = references[row['problem_sha256'], sample]
            tokens = tokenizer.encode(saved, add_special_tokens=False) if isinstance(saved, str) else saved
            targets = tokens[:rollout['max_new_tokens']]
            if not targets or any(token >= vocab_size for token in targets):
                raise ValueError(f'Invalid training tokens for RA reference {row["id"]}/{sample}')
            source = row['input_ids'] + targets[:-1]
            batch.append((torch.tensor([source], device=device), torch.tensor(targets, device=device)))
    return batch


def train_ra_batch(engine, batch, branch, beta, prior, generator):
    token_count = sum(labels.numel() for _, labels in batch)
    total_ce = prior.new_zeros(())
    kl = prior.new_zeros(())
    totals = torch.zeros_like(prior)
    with engine.train_mode():
        engine.optimizer_zero_grad()
        if branch == 'dense':
            # The batch prior is nonlinear. Collect the global mean without
            # retaining activations, then distribute its exact gradient over
            # microbatches. No weights change between the two passes.
            with torch.no_grad():
                for inputs, labels in batch:
                    totals += engine.module(inputs, labels, 'prior')
                mean = totals / token_count
                kl, prior_gradient = global_prior_kl(mean, prior)
            for inputs, labels in batch:
                ce, probabilities = engine.module(inputs, labels, branch)
                ((ce + beta * torch.dot(probabilities, prior_gradient)) / token_count).backward()
                total_ce += ce.detach()
        else:
            for inputs, labels in batch:
                draws = torch.rand(inputs.shape, generator=generator, device=inputs.device)
                ce, depths = engine.module(inputs, labels, branch, draws)
                (ce / token_count).backward()
                total_ce += ce.detach()
                totals += torch.bincount(depths - 1, minlength=prior.numel())
            # The paper gives the gate no update on Ragged steps. Keep AdamW
            # momentum and weight decay from updating unused gate parameters.
            for parameter in engine.module.module.model.early_exit_gate.parameters():
                parameter.grad = None
        loss = float(total_ce / token_count + beta * kl)
        if not math.isfinite(loss):
            raise FloatingPointError(f'Nonfinite RA loss at a {branch} step')
        gradient_norm = float(engine.optimizer_step())
    if not math.isfinite(gradient_norm):
        raise FloatingPointError(f'Nonfinite RA gradient at a {branch} step')
    return dict(mean_token_loss=loss, mean_token_ce=float(total_ce / token_count),
                global_prior_kl=float(kl) if branch == 'dense' else None,
                exit_depth_fractions=(totals / token_count).tolist(),
                gradient_norm=gradient_norm, loss_tokens=token_count)


def train_updates(config, output, device, observer, resume):
    opt, rollout, impl, ra = (config[key] for key in ('optimization', 'rollout', 'implementation', 'ragged_aware'))
    loops = student_budget(config)
    model = HFModelConfig(
        path=str((ROOT / config['model']['path']).resolve()), trust_remote_code=True, use_remove_padding=False,
        enable_gradient_checkpointing=opt['gradient_checkpointing'],
        override_config=dict(attn_implementation='sdpa', model_config=dict(total_ut_steps=loops)),
    )
    with observer.stage('model_load', echo=True):
        engine = OuroRAEngine(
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
    with observer.stage('data_prepare', echo=True):
        records, report = prepare_training_records(config, model.tokenizer, ROOT, observer=observer)
        references = load_references(ROOT, ra['reference_logs'], records, rollout['responses_per_prompt'])
        ordered_references = [references[row['problem_sha256'], sample] for row in records
                              for sample in range(rollout['responses_per_prompt'])]
        report['reference_hash'] = canonical_hash(ordered_references)
        report['reference_responses'] = len(ordered_references)
        report['retokenized_responses'] = sum(isinstance(value, str) for value in ordered_references)
        identity = canonical_hash([report['usable_prompt_hash'], report['reference_hash']])
    write_json(output / 'resolved_config.json', config)
    write_json(output / 'data_report.json', report)
    generator = torch.Generator(device=device).manual_seed(rank_seed(config['seed'], 0))
    data_rng = random.Random(config['seed'])
    completed = 0
    if resume:
        with observer.stage('checkpoint_restore', echo=True, checkpoint=str(resume)):
            completed = restore_update(engine, resume, output, config, identity, data_rng, generator)
    total = opt['updates']
    prior = poisson_prior(loops, ra['poisson_rate'], device=device)
    for update in range(completed, total):
        step = update + 1
        branch = 'dense' if update % 2 == 0 else 'ragged'
        start = time.perf_counter()
        with observer.stage('update', echo=True, update=step, total_updates=total, branch=branch):
            prompts = rollout['prompts_per_batch']
            indices = sample_rollout_indices(None, len(records), prompts, start=update * prompts)
            batch = reference_batch(records, indices, references, model.tokenizer, rollout, device)
            row = train_ra_batch(engine, batch, branch, ra['prior_beta'], prior, generator)
            row.update(update=step, branch=branch, responses=len(batch),
                       question_ids=[records[index]['id'] for index in indices],
                       learning_rate=engine.optimizer.param_groups[0]['lr'], seconds=time.perf_counter() - start)
            engine.lr_scheduler_step()
            model_due, resume_due = checkpoint_due(impl, step, total)
            if model_due or resume_due:
                with observer.stage('checkpoint_save', echo=True, update=step, export_model=model_due):
                    save_update(engine, output, config, step, identity, data_rng, generator, model_due)
            append_jsonl(output / 'metrics.jsonl', row)
            observer.event('update_metrics', echo=True, update=step, metrics=row)
    summary = dict(status='completed', completed_updates=total, configured_updates=total,
                   training_backend='verl', method='RA', data_report=report)
    write_json(output / 'summary.json', summary)
    return summary


def train(config, output, resume=None):
    config = validate_ra_config(config)
    if not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('verl RA requires one CUDA rank')
    status = assets_status(config, ROOT)
    if not status['ready']:
        raise ValueError(f'Training assets are incomplete: {status}')
    configure_cpu_threads()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    seed_everything(config['seed'])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'run.lock').open('a') as lock, TemporaryDirectory(prefix='.dist-', dir=output) as rendezvous:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and ((output / 'metrics.jsonl').exists() or (output / 'checkpoints').exists()):
            raise FileExistsError('Choose a new output or resume the existing RA run')
        dist.init_process_group('nccl', init_method=(Path(rendezvous) / 'store').as_uri(),
                                rank=0, world_size=1, device_id=device)
        try:
            with RunLogger(output / 'events_rank0.jsonl', output / 'console_rank0.log', 'train') as observer:
                with observer.stage('training_run', echo=True, training_backend='verl', run_name=config['run_name']):
                    return train_updates(config, output, device, observer, resume)
        finally:
            dist.destroy_process_group()
