"""RLTT with the public exit-PDF weighting and final-loop reference penalty."""

from functools import partial
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import validate_config
from .data import SEQUENTIAL_PROMPT_SAMPLING
from .execution import HF_RLTT, execution_mode
from .inference import integer_answer
from .ragged_aware import exit_probabilities


def validate_rltt_config(config):
    validate_config(config)
    algorithm, rollout, impl = (config[key] for key in ('algorithm', 'rollout', 'implementation'))
    route = algorithm['rad_tau']
    if (execution_mode(config) != HF_RLTT or algorithm['student_max_loops'] != 4
            or route['fixed'] != 1.0 or route.get('initial_thresholds')
            or impl['training_backend'] != 'verl' or impl['checkpoint_layout'] != 'split'
            or not impl['save_optimizer'] or config['evaluation'].get('every_updates', 0)
            or config['evaluation']['student_policy'] != 'ragged'):
        raise ValueError('RLTT requires full four-loop rollouts and verl split checkpoints')
    if config['data'].get('prompt_sampling') != SEQUENTIAL_PROMPT_SAMPLING:
        raise ValueError('RLTT uses the fixed training-file question order')
    if type(rollout['responses_per_prompt']) is not int or rollout['responses_per_prompt'] < 2:
        raise ValueError('RLTT needs at least two rollouts per question for group advantages')
    if rollout.get('mask_repetitive_suffix', False):
        raise ValueError('RLTT scores and trains on the same generated response')
    if type(impl['readout_chunk_size']) is not int or impl['readout_chunk_size'] < 1:
        raise ValueError('RLTT readout_chunk_size must be positive')
    opt = config['optimization']
    if any(value not in ('none', 'bf16') for value in
           (opt['mixed_precision'], opt.get('student_mixed_precision', opt['mixed_precision']))):
        raise ValueError('RLTT reference and policy support FP32 or BF16')
    beta = config['rltt']['kl_beta']
    if type(beta) not in (float, int) or not math.isfinite(beta) or beta < 0:
        raise ValueError('RLTT kl_beta must be finite and nonnegative')
    return config


def check_reward_targets(records):
    for row in records:
        if integer_answer(row['answer']) is None:
            raise ValueError(f'RLTT DAPO reward requires an integer answer for {row["id"]}')


def group_advantages(rewards):
    """Normalize each question independently, as in the verl GRPO estimator."""
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError('Expected rewards shaped [questions, at least two rollouts]')
    rewards = rewards.detach().float()
    return (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, keepdim=True) + 1e-6)


def sampled_log_probs(backend, states, labels, temperature, chunk_size, checkpoint_readout=False):
    def read(hidden, target):
        logits = backend.head(hidden) / temperature
        return -F.cross_entropy(logits, target, reduction='none')

    if checkpoint_readout and torch.is_grad_enabled():
        read_chunk = partial(checkpoint, read, use_reentrant=False)
    else:
        read_chunk = read
    return torch.cat([read_chunk(hidden, target) for hidden, target in zip(
        states.split(chunk_size), labels.split(chunk_size), strict=True)])


def response_loss(per_loop_log_probs, gates, advantage, reference_log_probs):
    """The per-response means in Eq. 6 and the released actor's final-loop K3."""
    weights = exit_probabilities(gates)
    weighted = (per_loop_log_probs * weights).sum(dim=0)
    policy = -advantage.detach() * weighted.mean()
    log_ratio = reference_log_probs.detach() - per_loop_log_probs[-1]
    kl = (torch.expm1(log_ratio) - log_ratio).mean()
    return policy, kl, weights.detach().mean(dim=1)
