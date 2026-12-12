from functools import partial
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .cfg import validate_config
from .dataset import SEQUENTIAL_PROMPT_SAMPLING
from .dispatch import MODE_M3, execution_mode
from .route_kv import StepRouteKV, _backbone, _checkpointed_replay_round, _run_round


def check_cfg_m3(config):
    validate_config(config)
    impl, rollout, opt = (config[key] for key in ('implementation', 'rollout', 'optimization'))
    if (execution_mode(config) != MODE_M3 or impl.get('training_backend') != 'verl'
            or config['algorithm']['student_max_loops'] != 4
            or impl['checkpoint_layout'] != 'split' or not impl['save_optimizer']
            or config['evaluation'].get('every_updates', 0)):
        raise ValueError('m3 requires a four-loop Ouro model, verl and split checkpoints')
    if config['data'].get('prompt_sampling') != SEQUENTIAL_PROMPT_SAMPLING:
        raise ValueError('m3 uses the fixed training-file question order')
    if type(rollout['responses_per_prompt']) is not int or not 1 <= rollout['responses_per_prompt'] <= 4:
        raise ValueError('m3 uses between one and four saved responses per question')
    if opt.get('student_mixed_precision', opt['mixed_precision']) not in ('none', 'bf16'):
        raise ValueError('m3 supports FP32 and BF16')
    if type(impl['readout_chunk_size']) is not int or impl['readout_chunk_size'] < 1:
        raise ValueError('m3 readout_chunk_size must be positive')
    settings = config['ragged_aware']
    for key, minimum in (('prior_beta', 0), ('poisson_rate', 1e-12)):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
            raise ValueError(f'Invalid m3 {key}: {value}')
    paths = settings['reference_logs']
    if not isinstance(paths, list) or not paths or any(not isinstance(path, str) or not path for path in paths):
        raise ValueError('m3 requires a list of local reference logs')
    return config


def load_references(root, paths, records, responses_per_prompt):

    wanted = {(row['problem_sha256'], sample) for row in records for sample in range(responses_per_prompt)}
    references = {}
    for path in paths:
        with (Path(root) / path).open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                row = json.loads(line)
                key = row['problem_sha256'], row['sample']
                if key not in wanted:
                    continue
                if key in references:
                    raise ValueError(f'Duplicate m3 reference {key} at {path}')
                if 'tokens' in row:
                    value = row['tokens']
                    valid = isinstance(value, list) and value and all(type(token) is int and token >= 0 for token in value)
                else:
                    value = row.get('text')
                    valid = isinstance(value, str) and bool(value.strip())
                if not valid:
                    raise ValueError(f'Empty or invalid m3 reference {key} at {path}')
                references[key] = value
        if references.keys() == wanted:
            return references
    missing = wanted - references.keys()
    raise ValueError(f'Missing {len(missing)}/{len(wanted)} m3 references, including {min(missing)}')


def exit_probabilities(gates):

    hazards = torch.stack(gates[:-1]).squeeze(-1).float().sigmoid()
    remaining = (1 - hazards).cumprod(0)
    entering = torch.cat((torch.ones_like(remaining[:1]), remaining[:-1]))
    return torch.cat((hazards * entering, remaining[-1:]))


def depth_prior(loops, rate, *, device=None):

    depths = torch.arange(1, loops + 1, dtype=torch.float32, device=device)
    return (depths * math.log(rate) - (depths + 1).lgamma()).softmax(0)


def prior_reg_kl(mean_probs, prior):
    log_ratio = mean_probs.clamp_min(torch.finfo(mean_probs.dtype).tiny).log() - prior.log()
    return (mean_probs * log_ratio).sum(), log_ratio + 1


def sample_route_states(backend, inputs, loops, draws):

    backbone = _backbone(backend, inputs, loops)
    if draws.shape != inputs.shape:
        raise ValueError('m3 needs one exit draw per input position')
    positions = torch.arange(inputs.size(1), device=inputs.device)
    use_checkpoint = torch.is_grad_enabled() and backend.model.is_gradient_checkpointing
    live = torch.ones_like(inputs, dtype=torch.bool)
    cdf = torch.zeros_like(draws, dtype=torch.float32)
    survival = torch.ones_like(cdf)
    depths = torch.zeros_like(inputs)
    previous = ()
    with backend.autocast():
        hidden = backbone.embed_tokens(inputs)
        rotary = backbone.rotary_emb(hidden, positions[None])
        selected = torch.zeros_like(hidden)
        for depth in range(loops):
            eligible = live[:, None, :, None]
            keep_cache = depth + 1 < loops
            if use_checkpoint:
                hidden, previous = _checkpointed_replay_round(
                    backbone, hidden, positions, rotary, depth, previous, eligible, False, keep_cache)
            else:
                cache = StepRouteKV(previous, eligible, detach_reused=False)
                hidden = _run_round(backbone, hidden, positions, rotary, depth, cache)
                previous = cache.effective if keep_cache else ()
            with torch.no_grad():
                if keep_cache:
                    hazard = backbone.early_exit_gate(hidden).squeeze(-1).float().sigmoid()
                    cdf = cdf + survival * hazard
                    survival = survival * (1 - hazard)
                    stop = live & (draws < cdf)
                else:
                    stop = live
                live = live & ~stop
                depths = torch.where(stop, depth + 1, depths)
            selected = torch.where(stop[..., None], hidden, selected)
    return selected[0], depths[0]


def token_ce(backend, states, labels, weights, chunk_size, checkpoint_readout):
    def weighted_ce(hidden, target, probability):
        loss = F.cross_entropy(backend.head(hidden), target, reduction='none')
        return (loss * probability).sum()

    read = weighted_ce
    if checkpoint_readout and torch.is_grad_enabled():
        read = partial(checkpoint, weighted_ce, use_reentrant=False)
    chunks = zip(states.split(chunk_size), labels.split(chunk_size), weights.split(chunk_size), strict=True)
    return sum(read(*chunk) for chunk in chunks)
