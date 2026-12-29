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
import torch.nn.functional as F
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.utils.checkpoint import checkpoint
from verl.trainer.config import CheckpointConfig
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.workers.config import DistillationLossConfig, FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from rtcore.ckpt_io import copy_resume_metrics, validate_resume_config
from rtcore.cfg import assets_status, student_budget, validate_training_config
from rtcore.cpu_env import configure_cpu_threads
from rtcore.dataset import SEQUENTIAL_PROMPT_SAMPLING, canonical_hash, prepare_training_records, sample_rollout_indices
from rtcore.telemetry import RunLogger, append_jsonl, write_json
from rtcore.base_arch import ModelAdapter, load_base_model
from rtcore.route_kv import run_route_replay, resolve_step_tau
from rtcore.seeds import rank_seed, seed_everything
from rtcore.dup_guard import REPETITION_FINISH_REASON, first_repetition_start
from rtcore.alt_obj import exit_probabilities

from .ckpt_mgr import checkpoint_due
from .dyn_gen import collect_dyn_rollouts
from .gen_batch import RolloutBatcher

ROOT = Path(__file__).resolve().parents[2]


def select_training_prefixes(generated, mask_repetitive_suffix):
    samples, lengths, repetition_starts = [], [], {}
    for item in generated:
        record, sample, response = item
        length = len(response.token_ids) - response.boundary_tokens
        start = first_repetition_start(response.token_ids) if mask_repetitive_suffix else None
        if start is not None:
            length = min(length, start)
            repetition_starts[record['id'], sample] = start
        if length:
            samples.append(item)
            lengths.append(length)
    return samples, lengths, repetition_starts


def _select_kv_align_positions(response, length, scope, max_positions):

    if response.finish_reason == REPETITION_FINISH_REASON or length <= 1 or max_positions <= 0:
        return torch.empty((0,), dtype=torch.long)
    if scope == 'exited_d1':
        pos = [t for t in range(1, length) if response.exit_depths[t] == 1]
    elif scope == 'all_decode':
        pos = list(range(1, length))
    else:
        raise ValueError(f'Unknown kv_align_scope: {scope}')
    if not pos:
        return torch.empty((0,), dtype=torch.long)
    if len(pos) > max_positions:

        indices = torch.linspace(0, len(pos) - 1, steps=max_positions).round().long().tolist()
        pos = [pos[i] for i in indices]
    return torch.tensor(pos, dtype=torch.long)


@torch.no_grad()
def build_batch(samples, teacher, loops, ragged, *, response_lengths=None, teacher_steering_weight=0.0,
                gate_max_truncated_tokens=2048, rollout_thresholds=None, gate_min_threshold=0.0,
                kv_align_weight=0.0, kv_align_scope='all_decode', kv_align_max_positions=2048):

    predictors, targets, depths, gate_max_positions = [], [], [], []
    want_kv = bool(ragged and kv_align_weight > 0.0)
    kv_pos_list, kv_k_list, kv_v_list, kv_counts = [], [], [], []
    if response_lengths is None:
        response_lengths = [len(response.token_ids) for _, _, response in samples]
    if rollout_thresholds is None:
        rollout_thresholds = [None] * len(samples)
    num_layers = teacher.model.config.num_hidden_layers
    n_kv_heads = teacher.model.config.num_key_value_heads
    head_dim = teacher.model.config.head_dim
    for (record, _, response), length, threshold in zip(
        samples, response_lengths, rollout_thresholds, strict=True
    ):
        prompt, tokens = record['input_ids'], response.token_ids
        if not prompt or not 0 < length <= len(tokens):
            raise ValueError('trainer requires a nonempty prompt and a valid response prefix')

        ids = torch.tensor(prompt + tokens[:length - 1])
        kv_pos = _select_kv_align_positions(response, length, kv_align_scope, kv_align_max_positions) if want_kv else None
        trace = teacher.response_trace(
            ids[None].to(teacher.device), loops, len(prompt) - 1,
            capture_last_kv_positions=kv_pos if (kv_pos is not None and kv_pos.numel() > 0) else None,
        )
        predictors.append(ids)
        target = trace.states[-1]
        if teacher_steering_weight:


            target = target.float()
            target = torch.add(target, target - trace.states[0].float(), alpha=teacher_steering_weight)
        targets.append(target.cpu())
        if ragged:
            depths.append(torch.tensor(response.exit_depths[:length]))
            decode_positions = max(0, length - 1)


            if response.finish_reason == REPETITION_FINISH_REASON:
                max_pos = 0
            elif threshold is not None and threshold < gate_min_threshold:
                max_pos = 0
            elif response.finish_reason == 'length':
                max_pos = min(decode_positions, gate_max_truncated_tokens)
            else:
                max_pos = decode_positions
            gate_max_positions.append(max_pos)
            if want_kv:
                if kv_pos.numel() > 0:
                    kv_pos_list.append(kv_pos)
                    kv_k_list.append(trace.last_kv[0])
                    kv_v_list.append(trace.last_kv[1])
                    kv_counts.append(int(kv_pos.numel()))
                else:

                    kv_pos_list.append(torch.zeros((1,), dtype=torch.long))
                    kv_k_list.append(torch.zeros((1, num_layers, n_kv_heads, head_dim), dtype=torch.bfloat16))
                    kv_v_list.append(torch.zeros((1, num_layers, n_kv_heads, head_dim), dtype=torch.bfloat16))
                    kv_counts.append(0)

    lengths = torch.tensor([len(states) for states in targets])
    batch = TensorDict({
        'input_ids': torch.nested.as_nested_tensor(predictors, layout=torch.jagged),
        'teacher_states': torch.nested.as_nested_tensor(targets, layout=torch.jagged),
        'loss_mask': torch.arange(lengths.max()) < lengths[:, None],
    }, batch_size=[len(samples)])
    if ragged:
        batch['exit_depths'] = torch.nested.as_nested_tensor(depths, layout=torch.jagged)
        batch['gate_max_positions'] = torch.tensor(gate_max_positions, dtype=torch.long)
        batch['gate_enabled'] = batch['gate_max_positions'] > 0
        if want_kv:
            batch['kv_align_positions'] = torch.nested.as_nested_tensor(kv_pos_list, layout=torch.jagged)
            batch['teacher_k4'] = torch.nested.as_nested_tensor(kv_k_list, layout=torch.jagged)
            batch['teacher_v4'] = torch.nested.as_nested_tensor(kv_v_list, layout=torch.jagged)
            batch['kv_align_count'] = torch.tensor(kv_counts, dtype=torch.long)
    tu.assign_non_tensor(batch, use_dynamic_bsz=False, micro_batch_size_per_gpu=1,
                         batch_item_count=len(samples))
    return batch


def readout_chunks(readout, student_states, teacher_states, chunk_size, checkpoint_readout):
    if checkpoint_readout:
        readout = partial(checkpoint, readout, use_reentrant=False)
    chunks = zip(student_states.split(chunk_size), teacher_states.split(chunk_size), strict=True)
    return [readout(predictors, targets) for predictors, targets in chunks]


def rkl_loss(student, teacher_readout, student_states, teacher_states, chunk_size, checkpoint_readout,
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


def topk_rkl_loss(student, teacher_readout, student_states, teacher_states, chunk_size,
                           checkpoint_readout, *, top_k, policy_config):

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

    old_log_p = log_p.detach()
    advantages = -kl_penalty(old_log_p, log_q, 'k1') * old_log_p.softmax(-1)

    loss, _ = compute_policy_loss_vanilla(
        old_log_prob=old_log_p, log_prob=log_p, advantages=advantages,
        response_mask=torch.ones_like(log_p, dtype=torch.bool), loss_agg_mode='seq-mean-token-sum',
        config=policy_config,
    )
    return loss


def _bounded_js(log_p, log_q):

    log_two = math.log(2.0)
    log_m = torch.logaddexp(log_p, log_q) - log_two
    return 0.5 * ((log_p.exp() * (log_p - log_m)).sum(-1)
                  + (log_q.exp() * (log_q - log_m)).sum(-1))


def _gate_grad_and_metrics(student, teacher_readout, all_states, teacher_states, *,
                           beta, temperature, chunk_size, gate_max_positions):

    if gate_max_positions <= 0 or all_states is None or len(all_states) != 4 or all_states[0].shape[0] <= 1:
        return None, None, dict(gate_loss=0.0, gate_expected_depth=None,
                                gate_p1=None, gate_p2=None, gate_p3=None, gate_p4=None,
                                gate_positions=0)

    stop = min(all_states[0].shape[0], int(gate_max_positions) + 1)
    if stop <= 1:
        return None, None, dict(gate_loss=0.0, gate_expected_depth=None,
                                gate_p1=None, gate_p2=None, gate_p3=None, gate_p4=None,
                                gate_positions=0)
    states = [value[1:stop].detach() for value in all_states]
    target = teacher_states[1:stop].detach()
    with torch.no_grad():
        chunk_size = max(1, int(chunk_size))
        costs = [[] for _ in states]
        for start in range(0, target.shape[0], chunk_size):
            end = min(target.shape[0], start + chunk_size)
            target_log_probs = teacher_readout(target[start:end]).log_softmax(-1)
            for index, state in enumerate(states):
                logits = student.head(state[start:end])
                costs[index].append(_bounded_js(logits.log_softmax(-1), target_log_probs))
        cost = torch.stack([torch.cat(parts) for parts in costs], dim=-1)
        depths = torch.arange(1, 5, device=cost.device, dtype=cost.dtype)
        oracle = (-(cost + beta * depths) / temperature).softmax(-1)
    gate = student.model.model.early_exit_gate
    with torch.enable_grad():
        weight = gate.weight.detach().float().clone().requires_grad_(True)
        bias = gate.bias.detach().float().clone().requires_grad_(True)
        gate_logits = [F.linear(state.float(), weight, bias) for state in states]
        probabilities = exit_probabilities(gate_logits)

        probabilities = probabilities.transpose(0, 1).clamp_min(torch.finfo(torch.float32).tiny)
        gate_loss = -(oracle * probabilities.log()).sum(-1).mean()
        grad_w, grad_b = torch.autograd.grad(gate_loss, (weight, bias))
    expected = (probabilities * depths).sum(-1).mean()
    means = probabilities.mean(0)
    return grad_w.detach(), grad_b.detach(), dict(
        gate_loss=float(gate_loss.detach()),
        gate_expected_depth=float(expected.detach()),
        gate_p1=float(means[0].detach()), gate_p2=float(means[1].detach()),
        gate_p3=float(means[2].detach()), gate_p4=float(means[3].detach()),
        gate_positions=int(states[0].shape[0]),
    )


def step_forward_m12(model, input_ids, teacher_states, exit_depths, readout, *, loops, precision,
                detach_reused, gate_co_adapt=False, kv_align_k_weight=0.5,
                refresh_layer0_kv=False,
                kv_align_positions=None, teacher_k4=None, teacher_v4=None):
    student = ModelAdapter(model, precision)
    first = input_ids.shape[1] - len(teacher_states)
    if exit_depths is None:
        trace = student.response_trace(input_ids, loops, first)
    else:
        trace = run_route_replay(student, input_ids, loops, first, exit_depths,
                             detach_reused=detach_reused,
                             return_all_states=gate_co_adapt,
                             refresh_layer0_kv=refresh_layer0_kv,
                             kv_align_positions=kv_align_positions,
                             teacher_k4=teacher_k4,
                             teacher_v4=teacher_v4,
                             kv_align_k_weight=kv_align_k_weight)
    response_loss = readout(student, trace.states[-1], teacher_states)
    if not gate_co_adapt and trace.kv_align_loss is None:
        return response_loss
    return response_loss, trace.all_states, trace.kv_align_loss, trace.kv_align_metrics


class TrainerEngineM12(FSDPEngine):


    defer_optimizer_load = False

    def __init__(self, *args, config):
        self.cfg_m12 = config
        self.gate_optimizer = None
        self.teacher_readout = None
        self._gate_w_grad = None
        self._gate_b_grad = None
        self._gate_valid_count = 0
        self._gate_step_metrics = []
        self._gate_current_beta = float(config['algorithm'].get('gate_cost_beta', 0.0))
        self._kv_step_metrics = []
        self._kl_step_losses = []
        self.defer_optimizer_load = os.environ.get('RT_DEFER_OPT_LOAD') == '1'
        super().__init__(*args)

    def optimizer_step(self):


        if self.defer_optimizer_load:
            self.to('cuda', model=False, optimizer=True, grad=False)
        return super().optimizer_step()

    def _build_module(self):
        model = super()._build_module()
        algorithm = self.cfg_m12['algorithm']
        opt = self.cfg_m12['optimization']
        if algorithm['student_policy'] == 'ragged':


            model.model.early_exit_gate.requires_grad_(False)
            model.config.rt_student_policy = 'ragged'
        model.forward = MethodType(partial(
            step_forward_m12, loops=student_budget(self.cfg_m12),
            precision=opt.get('student_mixed_precision', opt['mixed_precision']),
            detach_reused=algorithm.get('rad_detach_reused_kv', False),
            gate_co_adapt=algorithm.get('gate_co_adapt', False),
            kv_align_k_weight=float(algorithm.get('kv_align_k_weight', 0.5)),
            refresh_layer0_kv=bool(algorithm.get('refresh_layer0_kv', False)),
        ), model)
        return model

    def _gate_module(self):
        inner = self.module.module if hasattr(self.module, 'module') else self.module
        return inner.model.early_exit_gate

    def ensure_gate_optimizer(self):
        if not self.cfg_m12['algorithm'].get('gate_co_adapt', False):
            return None
        if self.gate_optimizer is None:
            gate = self._gate_module()
            opt = self.cfg_m12['optimization']
            self.gate_optimizer = torch.optim.AdamW(
                [gate.weight, gate.bias],
                lr=float(self.cfg_m12['algorithm']['gate_lr']),
                betas=tuple(opt['betas']),
                eps=float(opt['eps']),
                weight_decay=float(opt['weight_decay']),
            )
        return self.gate_optimizer

    def reset_step_trackers(self, *, beta=0.0, teacher_readout=None):
        self.teacher_readout = teacher_readout
        self._gate_current_beta = float(beta)
        self._gate_w_grad = None
        self._gate_b_grad = None
        self._gate_valid_count = 0
        self._gate_step_metrics = []
        self._kv_step_metrics = []
        self._kl_step_losses = []

    def reset_gate_step(self, *, beta, teacher_readout):
        self.reset_step_trackers(beta=beta, teacher_readout=teacher_readout)

    def collect_kv_metrics(self):
        metrics = {}
        if self._kl_step_losses:
            metrics['backbone_kl_loss_mean'] = sum(self._kl_step_losses) / len(self._kl_step_losses)
        valid = [m for m in self._kv_step_metrics if m is not None and m.get('kv_positions', 0) > 0]
        if valid:
            metrics['kv_align_active_responses'] = len(valid)
            metrics['kv_align_loss_mean'] = sum(m['kv_loss'] for m in valid) / len(valid)
            metrics['kv_align_vdist1_mean'] = sum(m['kv_vdist1'] for m in valid) / len(valid)
            metrics['kv_align_kdist1_mean'] = sum(m['kv_kdist1'] for m in valid) / len(valid)
            metrics['kv_align_positions'] = [m['kv_positions'] if m else 0 for m in self._kv_step_metrics]
        elif self.cfg_m12['algorithm'].get('kv_align_weight', 0.0) > 0:
            metrics['kv_align_active_responses'] = 0
            metrics['kv_align_loss_mean'] = None
            metrics['kv_align_vdist1_mean'] = None
            metrics['kv_align_kdist1_mean'] = None
        return metrics

    def step_gate_optimizer(self):
        gate_metrics = dict(
            gate_loss=[m['gate_loss'] for m in self._gate_step_metrics],
            gate_expected_depth=[m['gate_expected_depth'] for m in self._gate_step_metrics],
            gate_p1=[m['gate_p1'] for m in self._gate_step_metrics],
            gate_p2=[m['gate_p2'] for m in self._gate_step_metrics],
            gate_p3=[m['gate_p3'] for m in self._gate_step_metrics],
            gate_p4=[m['gate_p4'] for m in self._gate_step_metrics],
            gate_positions=[m['gate_positions'] for m in self._gate_step_metrics],
            gate_active_responses=int(self._gate_valid_count),
            gate_effective_beta=float(self._gate_current_beta),
        )
        valid = [m for m in self._gate_step_metrics if m['gate_positions'] > 0]
        if valid:
            gate_metrics['gate_loss_mean'] = sum(m['gate_loss'] for m in valid) / len(valid)
            gate_metrics['gate_expected_depth_mean'] = sum(m['gate_expected_depth'] for m in valid) / len(valid)
            for k in ('gate_p1', 'gate_p2', 'gate_p3', 'gate_p4'):
                gate_metrics[f'{k}_mean'] = sum(m[k] for m in valid) / len(valid)
        else:
            gate_metrics['gate_loss_mean'] = None
            gate_metrics['gate_expected_depth_mean'] = None
            for k in ('gate_p1', 'gate_p2', 'gate_p3', 'gate_p4'):
                gate_metrics[f'{k}_mean'] = None

        if self._gate_valid_count <= 0 or self._gate_w_grad is None:
            gate_metrics['gate_grad_norm'] = 0.0
            return gate_metrics

        optimizer = self.ensure_gate_optimizer()
        gate = self._gate_module()
        device = gate.weight.device
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value) and value.device != device:
                    state[key] = value.to(device)
        count = float(self._gate_valid_count)
        gate.weight.grad = (self._gate_w_grad / count).to(device=device, dtype=gate.weight.dtype)
        gate.bias.grad = (self._gate_b_grad / count).to(device=device, dtype=gate.bias.dtype)
        clip_norm = float(self.cfg_m12['algorithm'].get('gate_clip_grad', 1.0))
        grad_norm = float(torch.nn.utils.clip_grad_norm_([gate.weight, gate.bias], clip_norm))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        gate_metrics['gate_grad_norm'] = grad_norm
        self._gate_w_grad = None
        self._gate_b_grad = None
        return gate_metrics

    def forward_step(self, micro_batch, loss_function, forward_only):
        if len(micro_batch) != 1:
            raise ValueError('trainer trains one unpadded response per microbatch')
        batch = micro_batch.to(next(self.module.parameters()).device)
        input_ids = batch['input_ids'].values()[None]
        depths = batch['exit_depths'].values() if 'exit_depths' in batch else None
        long_replay_flag = depths is not None and input_ids.is_cuda and input_ids.size(1) > 16_384


        algorithm = self.cfg_m12['algorithm']
        gate_co_adapt = algorithm.get('gate_co_adapt', False)
        kv_align_weight = float(algorithm.get('kv_align_weight', 0.0))
        kv_count = int(batch['kv_align_count'][0]) if 'kv_align_count' in batch else 0
        extra_kwargs = {}
        if kv_align_weight > 0.0 and kv_count > 0:
            extra_kwargs = dict(
                kv_align_positions=batch['kv_align_positions'].values()[:kv_count],
                teacher_k4=batch['teacher_k4'].values()[:kv_count],
                teacher_v4=batch['teacher_v4'].values()[:kv_count],
            )
        with torch.autograd.graph.save_on_cpu(pin_memory=True) if long_replay_flag else nullcontext():
            result = self.module(
                input_ids, batch['teacher_states'].values(), depths, loss_function, **extra_kwargs
            )
        kv_align_loss = None
        kv_align_metrics = None
        if isinstance(result, tuple):
            response_loss, all_states, kv_align_loss, kv_align_metrics = result
        else:
            response_loss, all_states = result, None
        kl_mean = response_loss.mean()
        if not forward_only:
            if hasattr(self, '_kl_step_losses'):
                self._kl_step_losses.append(float(kl_mean.detach()))
            if kv_align_weight > 0.0 and hasattr(self, '_kv_step_metrics'):
                self._kv_step_metrics.append(kv_align_metrics)
        if gate_co_adapt and not forward_only:
            if self.teacher_readout is None:
                raise RuntimeError('gate_co_adapt requires teacher_readout before forward_step')
            gate_max_positions = int(batch['gate_max_positions'][0]) if 'gate_max_positions' in batch else 0
            student = ModelAdapter(
                self.module.module if hasattr(self.module, 'module') else self.module,
                self.cfg_m12['optimization'].get(
                    'student_mixed_precision', self.cfg_m12['optimization']['mixed_precision']),
            )
            gw, gb, metrics = _gate_grad_and_metrics(
                student,
                self.teacher_readout,
                all_states,
                batch['teacher_states'].values(),
                beta=self._gate_current_beta,
                temperature=float(algorithm.get('gate_temperature', 0.05)),
                chunk_size=int(self.cfg_m12['implementation']['readout_chunk_size']),
                gate_max_positions=gate_max_positions,
            )
            self._gate_step_metrics.append(metrics)
            if gw is not None:
                self._gate_w_grad = gw if self._gate_w_grad is None else (self._gate_w_grad + gw)
                self._gate_b_grad = gb if self._gate_b_grad is None else (self._gate_b_grad + gb)
                self._gate_valid_count += 1
        combined = kl_mean if kv_align_loss is None else (kl_mean + kv_align_weight * kv_align_loss)

        loss = combined / tu.get(micro_batch, 'batch_item_count')
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite trainer loss')
        return loss, {'loss': loss.detach().item(), 'metrics': {}}


def save_update(engine, output, config, update, data_identity, data_rng, generator, export_model):
    folder = output / 'ckpts' / f'step_{update:06d}'

    lock_path = os.environ.get('RT_CKPT_LOCK')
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
            if engine.gate_optimizer is not None:
                state['gate_optimizer'] = engine.gate_optimizer.state_dict()
            torch.save(state, pending / 'rng_state.pt')
            write_json(pending / 'ckpt_cfg.json', config)
            write_json(pending / 'ckpt.done.json', dict(
                completed_updates=update, world_size=1, resumable=True, training_backend='verl',
                config_hash=canonical_hash(config), data_identity=data_identity, exported_model=export_model,
            ))
            latest = Path(temporary) / 'latest'
            latest.symlink_to(folder.name, target_is_directory=True)
            pending.rename(folder)
            latest.replace(folder.parent / 'latest')
        for previous in folder.parent.glob('step_*'):
            marker = previous / 'ckpt.done.json'
            if previous != folder and not previous.is_symlink() and marker.is_file():
                info = json.loads(marker.read_text())
                if info.get('training_backend') == 'verl' and info['completed_updates'] < update and not info['exported_model']:
                    shutil.rmtree(previous)


def restore_update(engine, resume, output, config, data_identity, data_rng, generator, *, allow_fixed_tau_change=False):
    resume = Path(resume)
    marker = json.loads((resume / 'ckpt.done.json').read_text())
    saved = json.loads((resume / 'ckpt_cfg.json').read_text())
    if (marker.get('training_backend') != 'verl' or not marker['resumable'] or marker['world_size'] != 1
            or marker['config_hash'] != canonical_hash(saved) or marker['data_identity'] != data_identity):
        raise ValueError('Resume needs a complete matching single-GPU verl checkpoint')
    completed = marker['completed_updates']
    validate_resume_config(saved, config, completed, allow_fixed_tau_change=allow_fixed_tau_change)
    metrics = output / 'step_log.jsonl'
    if metrics.exists() and any(json.loads(line)['update'] > completed for line in metrics.read_text().splitlines()):
        raise ValueError('Run log is newer than the requested checkpoint')
    engine.load_checkpoint(str(resume), del_local_after_load=False)
    state = torch.load(resume / 'rng_state.pt', map_location='cpu', weights_only=True)
    data_rng.setstate(state['data_rng'])
    generator.set_state(state['rollout_rng'])
    if engine.scaler is not None:
        engine.scaler.load_state_dict(state['loss_scaler'])
    if 'gate_optimizer' in state and config['algorithm'].get('gate_co_adapt', False):
        engine.ensure_gate_optimizer().load_state_dict(state['gate_optimizer'])
    copy_resume_metrics(resume, output, completed)
    return completed


def train(config, output, device_name, resume=None, stop_after_updates=None, *, allow_fixed_tau_change=False):
    resume = Path(resume).resolve() if resume is not None else None
    config = validate_training_config(config, resume=resume)
    if device_name == 'cpu' or not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('verl trainer requires one CUDA rank')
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
        if not resume and ((output / 'step_log.jsonl').exists() or (output / 'ckpts').exists()):
            raise FileExistsError('Choose a new output or resume the existing verl run')
        dist.init_process_group('nccl', init_method=(Path(rendezvous) / 'store').as_uri(),
                                rank=0, world_size=1, device_id=device)
        try:
            with RunLogger(output / 'trace_r0.jsonl', output / 'stdout_r0.log', 'train', 0) as observer:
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
    with TemporaryDirectory(prefix='.tmp_w-', dir=output) as snapshot:
        with observer.stage('inference_weights_save', echo=True, update=update+1, weight_version=update):
            engine.module.module.save_pretrained(snapshot, state_dict=engine.module.state_dict())
            if config['rollout'].get('stop_at_question'):
                shutil.copyfile(ROOT / config['model']['path'] / 'tokenizer.json', Path(snapshot) / 'tokenizer.json')
        responses = collect_dyn_rollouts(student, snapshot, config, selected, update, generator, output, gpu, observer)
    samples = []
    for (record, sample), (ident, index, response, _) in zip(pairs, responses, strict=True):
        if (record['id'], sample) != (ident, index):
            raise RuntimeError('mode-m1 rollout order mismatch')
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
        engine = TrainerEngineM12(
            model, FSDPEngineConfig(
                fsdp_size=1, model_dtype='fp32', use_orig_params=True,
                use_remove_padding=False, use_torch_compile=False,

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


            engine.scaler = ShardedGradScaler(growth_interval=400)
        student = ModelAdapter(engine.module, student_precision)
        teacher, _ = load_base_model(model_dir, 'cpu', teacher_precision, gradient_checkpointing=False)
        teacher.model.eval().requires_grad_(False)
    tokenizer = model.tokenizer
    with observer.stage('data_prepare', echo=True):
        records, report = prepare_training_records(config, tokenizer, ROOT, observer=observer)
    write_json(output / 'cfg_resolved.json', config)
    write_json(output / 'data_meta.json', report)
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
    readout_loss = partial(rkl_loss, forward_kl_weight=forward_kl_weight)
    if student_top_k:
        readout_loss = partial(topk_rkl_loss, top_k=student_top_k, policy_config=DistillationLossConfig(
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
                    boundary_tokens = sum(response.boundary_tokens for _, _, response in generated)
                    masked_tokens = sum(len(response.token_ids) for _, _, response in generated) - loss_tokens - boundary_tokens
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
                    sample_thresholds = [
                        resolve_step_tau(
                            algorithm['rad_tau'], config['seed'], record['problem_sha256'], update, sample=sample
                        )
                        for record, sample, _ in samples
                    ] if ragged else None
                    batch = build_batch(
                        samples, teacher, teacher_loops, ragged, response_lengths=loss_lengths,
                        teacher_steering_weight=teacher_steering_weight,
                        gate_max_truncated_tokens=algorithm.get('gate_max_truncated_tokens', 2048),
                        rollout_thresholds=sample_thresholds,
                        gate_min_threshold=algorithm.get('gate_min_threshold', 0.0),
                        kv_align_weight=float(algorithm.get('kv_align_weight', 0.0)),
                        kv_align_scope=algorithm.get('kv_align_scope', 'all_decode'),
                        kv_align_max_positions=int(algorithm.get('kv_align_max_positions', 2048)),
                    )
                    teacher.model.to('cpu')
                    teacher_head.to(device)
                with observer.stage('verl_train_batch', echo=True, update=step, responses=len(samples)):
                    engine.to('cuda', optimizer=not engine.defer_optimizer_load)
                    if engine.defer_optimizer_load:
                        observer.event('optimizer_load_deferred', update=step)
                    scaler = engine.scaler
                    gate_co_adapt = algorithm.get('gate_co_adapt', False)
                    effective_beta = 0.0
                    if gate_co_adapt:
                        target_beta = float(algorithm.get('gate_cost_beta', 0.0))
                        beta_warmup = int(algorithm.get('gate_beta_warmup_steps', 0))
                        effective_beta = (
                            target_beta * min(1.0, step / beta_warmup) if beta_warmup > 0 else target_beta
                        )
                    with engine.train_mode():
                        for _ in range(16):
                            scale = scaler.get_scale() if scaler is not None else None
                            engine.reset_step_trackers(
                                beta=effective_beta,
                                teacher_readout=teacher.head if gate_co_adapt else None,
                            )
                            result = engine.train_batch(batch, readout)
                            gradient_norm = float(result['metrics']['grad_norm'])
                            if math.isfinite(gradient_norm):
                                break


                            if scaler is None or scaler.get_scale() >= scale:
                                raise FloatingPointError('Nonfinite trainer gradient norm')
                            observer.event('fp16_loss_scale_backoff', echo=True, update=step,
                                           previous_scale=scale, loss_scale=scaler.get_scale())
                        else:
                            raise FloatingPointError('Nonfinite trainer gradients after FP16 loss scale retries')
                        gate_metrics = engine.step_gate_optimizer() if gate_co_adapt else {}
                        kv_metrics = engine.collect_kv_metrics()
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
                               dropped_repetitive_responses=sum(start == 0 for start in repetition_starts.values()))
                    if rollout.get('stop_at_question'):
                        row['boundary_masked_tokens'] = boundary_tokens
                if ragged:
                    depth_sum = sum(sum(response.exit_depths[1:]) for _, _, response in samples)
                    decode_tokens = row['response_tokens'] - len(samples)
                    row['mean_rollout_decode_depth'] = depth_sum / decode_tokens if decode_tokens else None
                    thresholds = {}
                    for record, sample, response in generated:
                        threshold = resolve_step_tau(
                            algorithm['rad_tau'], config['seed'], record['problem_sha256'], update,
                            sample=sample)
                        depths = response.exit_depths[1:]
                        item = thresholds.setdefault(str(threshold), dict(tokens=0, depth_sum=0,
                                                                             truncated=0))
                        item['tokens'] += len(depths)
                        item['depth_sum'] += sum(depths)
                        item['truncated'] += int(response.finish_reason == 'length')
                    row['rollout_thresholds'] = {
                        threshold: dict(mean_depth=(value['depth_sum'] / value['tokens']
                                                   if value['tokens'] else None),
                                        tokens=value['tokens'],
                                        truncated_responses=value['truncated'])
                        for threshold, value in thresholds.items()
                    }
                    if algorithm.get('gate_co_adapt', False):
                        row.update(gate_metrics)
                    if kv_metrics:
                        row.update(kv_metrics)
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
                            entry['exit_threshold'] = resolve_step_tau(
                                algorithm['rad_tau'], config['seed'], record['problem_sha256'], update, sample=sample)
                        if mask_repetitive_suffix:
                            start = repetition_starts.get((record['id'], sample))
                            size = len(response.token_ids) - response.boundary_tokens
                            entry.update(repetition_start=start, dropped_for_repetition=start == 0,
                                         loss_tokens=size if start is None else min(start,size))
                            if rollout.get('stop_at_question'):
                                entry['boundary_tokens'] = response.boundary_tokens
                        append_jsonl(output / 'samples_r0.jsonl', entry)
                append_jsonl(output / 'step_log.jsonl', row)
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
    write_json(output / 'run_summary.json', summary)
    return summary
