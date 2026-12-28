import random
import weakref

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .kv_buf import TensorBuffer
from .base_arch import LoopTrace
from .seeds import sample_seed


def resolve_step_tau(settings, seed, problem_hash, update, *, sample=None):

    warmup = settings.get("warmup_per_rollout")
    if warmup is not None and update < settings.get("warmup_steps", 0):
        if sample is None:
            raise ValueError("A response index is required for warmup_per_rollout")
        return warmup[sample]
    per_rollout = settings.get("per_rollout")
    if per_rollout is not None:
        if sample is None:
            raise ValueError("A response index is required for rad_tau.per_rollout")
        return per_rollout[sample]
    initial = settings.get("initial_thresholds", [])
    if update < len(initial):
        return initial[update]
    if settings.get("fixed") is not None:
        return settings["fixed"]
    rng = random.Random(sample_seed(seed, problem_hash, update))
    if rng.random() < settings["low_probability"]:
        return rng.uniform(*settings["low_range"])
    return rng.choice(settings["anchors"])


def check_stop_cdf(gates, threshold):

    if threshold == 1.0:
        return False
    remaining = torch.ones_like(gates[0][:, -1, 0])
    probabilities = []
    for gate in gates:
        hazard = gate[:, -1, 0].sigmoid()
        probabilities.append(hazard * remaining)
        remaining = remaining * (1 - hazard)
    return bool((torch.stack(probabilities, -1).cumsum(-1)[..., -1] >= threshold).all())


class DynRouteCache:

    policy = "ragged_kv"

    def __init__(self, model, loops):
        self.owner = weakref.ref(model)
        self.loops = loops
        self.layers = model.config.num_hidden_layers
        self.keys = [TensorBuffer(2) for _ in range(self.layers)]
        self.values = [TensorBuffer(2) for _ in range(self.layers)]
        self.indices = [TensorBuffer(0) for _ in range(loops)]
        self.positions = 0
        self.physical_slots = 0
        self._new_slots = []
        self._read_index = None

    def validate(self, model, loops):
        if torch.is_grad_enabled() or model.training:
            raise ValueError("Ragged rollout requires evaluation mode and no_grad")
        if self.owner() is not model or self.loops != loops:
            raise ValueError("A ragged cache belongs to one model, request and maximum depth")

    def begin_depth(self, positions):
        depth = len(self._new_slots)
        start = self.physical_slots
        self.physical_slots += positions.numel()
        slots = torch.arange(start, self.physical_slots, device=positions.device)
        self._new_slots.append(slots)
        self._read_index = torch.cat((self.indices[depth].value(), slots)) if self.positions else None

    def update(self, keys, values, layer_idx, *args, **kwargs):
        depth, layer = divmod(layer_idx, self.layers)
        if depth != len(self._new_slots) - 1 or self.keys[layer].size + keys.shape[2] != self.physical_slots:
            raise RuntimeError("Out-of-order ragged KV append")
        stored_k = self.keys[layer].append(keys)
        stored_v = self.values[layer].append(values)
        if self._read_index is None:
            return keys, values
        return stored_k.index_select(2, self._read_index), stored_v.index_select(2, self._read_index)

    def finish(self):
        if any(buffer.size != self.physical_slots for buffer in self.keys):
            raise RuntimeError("dyn-kv layers did not append their full slot range")
        for depth, buffer in enumerate(self.indices):
            buffer.append(self._new_slots[min(depth, len(self._new_slots) - 1)])
        self.positions += self._new_slots[0].numel()
        self._new_slots.clear()
        self._read_index = None


class StepRouteKV:


    def __init__(self, previous, live, detach_reused):
        self.previous = previous
        self.live = live
        self.detach_reused = detach_reused
        self.effective = []

    def update(self, keys, values, layer_idx, *args, **kwargs):
        pair = keys, values
        if self.previous:
            start = len(self.effective)
            prior = self.previous[start:start + 2]
            if self.detach_reused:
                prior = tuple(tensor.detach() for tensor in prior)
            pair = tuple(torch.where(self.live, current, old) for current, old in zip(pair, prior, strict=True))
        self.effective.extend(pair)
        return pair


def _backbone(backend, ids, loops):
    backbone = backend.model.model
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError("Ragged Ouro expects one nonempty, unpadded sequence")
    if not 1 <= loops <= backbone.total_ut_steps:
        raise ValueError("Invalid ragged Ouro maximum depth")
    if backbone.has_sliding_layers or backbone.config.attention_dropout != 0:
        raise ValueError("Ragged Ouro currently requires full attention with zero dropout")
    return backbone


def _run_layer(layer, hidden, positions, rotary, depth, cache):

    return layer.forward(hidden, attention_mask=None, position_ids=positions[None],
                         past_key_value=cache, cache_position=positions,
                         position_embeddings=rotary, current_ut=depth)


def _run_round(backbone, hidden, positions, rotary, depth, cache):
    for layer in backbone.layers:
        hidden = _run_layer(layer, hidden, positions, rotary, depth, cache)
    return backbone.norm(hidden)


def _checkpointed_replay_round(backbone, hidden, positions, rotary, depth, previous,
                               live, detach_reused, keep_cache):
    effective = []
    for index, layer in enumerate(backbone.layers):
        prior = previous[2 * index:2 * index + 2]

        def layer_forward(hidden, *prior, layer=layer):
            cache = StepRouteKV(prior, live, detach_reused)
            hidden = _run_layer(layer, hidden, positions, rotary, depth, cache)
            return (hidden, *cache.effective) if keep_cache else (hidden,)

        hidden, *pair = checkpoint(layer_forward, hidden, *prior, use_reentrant=False)
        effective.extend(pair)
    return backbone.norm(hidden), effective


def run_route_decode(backend, ids, loops, threshold, cache=None):
    backbone = _backbone(backend, ids, loops)
    if not 0 < threshold <= 1:
        raise ValueError("Ragged Ouro threshold must be in (0, 1]")
    prefill = cache is None
    if prefill:
        cache = DynRouteCache(backend.model, loops)
    if not isinstance(cache, DynRouteCache):
        raise ValueError("Ragged rollout requires its own physical KV cache")
    cache.validate(backend.model, loops)
    length = ids.shape[1]
    if (not prefill and length != 1) or cache.positions + length > backend.max_context_length:
        raise ValueError("Invalid ragged decode length or context limit")
    with backend.autocast():
        hidden = backbone.embed_tokens(ids)
        positions = torch.arange(cache.positions, cache.positions + length, device=ids.device)
        rotary = backbone.rotary_emb(hidden, positions[None])
        states, gates = [], []
        for depth in range(loops):
            cache.begin_depth(positions)
            hidden = _run_round(backbone, hidden, positions, rotary, depth, cache)
            states.append(hidden)
            if not prefill and depth + 1 < loops and threshold < 1.0:
                gates.append(backbone.early_exit_gate(hidden))
                if check_stop_cdf(gates, threshold):
                    break
    cache.finish()
    return LoopTrace(tuple(states), tuple(gates), cache=cache,
                     exits=torch.full_like(ids, len(states)), executed_token_loops=length * len(states))


def _compute_loop1_kv_alignment(previous, first, kv_positions, teacher_k4, teacher_v4, k_weight):

    num_layers = len(previous) // 2
    abs_pos = first + kv_positions.to(device=previous[0].device, dtype=torch.long)
    v_sum = previous[0].new_zeros((), dtype=torch.float32)
    k_sum = previous[0].new_zeros((), dtype=torch.float32)
    for layer_idx in range(num_layers):
        v1 = previous[2 * layer_idx + 1][0, :, abs_pos, :].transpose(0, 1).float()
        vt = teacher_v4[:, layer_idx].to(device=v1.device, dtype=torch.float32)
        v_sum = v_sum + (1.0 - F.cosine_similarity(v1, vt, dim=-1)).mean()
        if k_weight > 0.0:
            k1 = previous[2 * layer_idx][0, :, abs_pos, :].transpose(0, 1).float()
            kt = teacher_k4[:, layer_idx].to(device=k1.device, dtype=torch.float32)
            k_sum = k_sum + (1.0 - F.cosine_similarity(k1, kt, dim=-1)).mean()
    v_mean = v_sum / float(num_layers)
    k_mean = k_sum / float(num_layers)
    loss = v_mean + float(k_weight) * k_mean
    return loss, dict(kv_vdist1=float(v_mean.detach()), kv_kdist1=float(k_mean.detach()),
                      kv_loss=float(loss.detach()), kv_positions=int(abs_pos.numel()))


def _rotate_half(value):
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _refresh_layer0_kv(backbone, hidden, rotary):

    return _refresh_layer_kv(backbone, hidden, rotary, 0)


def _refresh_layer_kv(backbone, hidden, rotary, layer_idx):

    layer = backbone.layers[layer_idx]
    attn = layer.self_attn
    normed = layer.input_layernorm(hidden)
    hidden_shape = (*normed.shape[:-1], -1, attn.head_dim)
    keys = attn.k_proj(normed).view(hidden_shape).transpose(1, 2)
    values = attn.v_proj(normed).view(hidden_shape).transpose(1, 2)
    cos, sin = rotary
    keys = keys * cos.unsqueeze(1) + _rotate_half(keys) * sin.unsqueeze(1)
    return keys, values


def run_route_replay(backend, inputs, loops, first, rollout_depths, *, detach_reused=False,
                 full_kv=False, return_all_states=False, refresh_layer0_kv=False,
                 refresh_layer=None,
                 kv_align_positions=None, teacher_k4=None, teacher_v4=None, kv_align_k_weight=0.5):

    backbone = _backbone(backend, inputs, loops)
    depths = torch.cat((inputs.new_full((first,), loops), rollout_depths)).reshape(1, -1)
    if depths.shape != inputs.shape:
        raise ValueError("Replay depths must align with the consumed tokens")
    if full_kv:

        depths = torch.full_like(depths, loops)
    positions = torch.arange(inputs.shape[1], device=inputs.device)
    use_checkpoint = torch.is_grad_enabled() and backend.model.is_gradient_checkpointing
    kv_align_loss = None
    kv_align_metrics = None
    want_kv_align = (
        kv_align_positions is not None
        and teacher_v4 is not None
        and kv_align_positions.numel() > 0
    )
    with backend.autocast():
        hidden = backbone.embed_tokens(inputs)
        rotary = backbone.rotary_emb(hidden, positions[None])
        previous = ()
        selected = None
        all_states = []
        for depth in range(loops):
            live = (depths >= depth + 1)[:, None, :, None]
            keep_cache = depth + 1 < loops or (depth == 0 and want_kv_align)
            if use_checkpoint:
                hidden, previous = _checkpointed_replay_round(
                    backbone, hidden, positions, rotary, depth, previous, live, detach_reused, keep_cache)
            else:
                cache = StepRouteKV(previous, live, detach_reused)
                hidden = _run_round(backbone, hidden, positions, rotary, depth, cache)
                previous = cache.effective if keep_cache else ()
            if depth == 0 and keep_cache and len(previous) >= 2:
                target_layer = 0 if refresh_layer0_kv else refresh_layer
                if target_layer is not None:
                    if not isinstance(target_layer, int) or not 0 <= target_layer < len(backbone.layers):
                        raise ValueError("refresh_layer must identify a valid backbone layer")
                    k_ref, v_ref = _refresh_layer_kv(backbone, hidden, rotary, target_layer)
                    start = 2 * target_layer
                    previous = [*previous[:start], k_ref, v_ref, *previous[start + 2:]]
            if depth == 0 and want_kv_align:
                kv_align_loss, kv_align_metrics = _compute_loop1_kv_alignment(
                    previous, first, kv_align_positions, teacher_k4, teacher_v4, kv_align_k_weight
                )
            state = hidden[0, first:]
            if return_all_states:
                all_states.append(state.detach())
            selected = state if selected is None else torch.where(
                (rollout_depths == depth + 1)[:, None], state, selected)
    return LoopTrace((selected,), (), executed_token_loops=inputs.numel() * loops,
                     all_states=tuple(all_states) if return_all_states else None,
                     kv_align_loss=kv_align_loss, kv_align_metrics=kv_align_metrics)
