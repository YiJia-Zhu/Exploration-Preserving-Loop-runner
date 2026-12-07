"""Tests for RLTT reward grouping, latent credit, and full-depth FSDP replay."""
from contextlib import nullcontext
import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel
from verl.workers.config import FSDPOptimizerConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from ep_loop.config import load_config
from ep_loop.fastpath.rltt_training import OuroRLTTEngine, reference_batch, score_samples, train_rltt_batch
from ep_loop.inference import GeneratedResponse
from ep_loop.ouro import tiny_ouro
from ep_loop.rltt import group_advantages, response_loss

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/Ouro-1.4B-Thinking'


def test_group_advantages_are_normalized_per_prompt():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0],
                            [0.0, 0.0, 0.0, 1.0]], requires_grad=True)
    actual = group_advantages(rewards)
    assert not actual.requires_grad
    torch.testing.assert_close(actual, torch.tensor(
        [[.8660254, -.8660254, -.8660254, .8660254], [0., 0., 0., 0.], [-.5, -.5, -.5, 1.5]]))


def test_rltt_assigns_credit_to_all_loops_and_kl_to_final_only():
    log_probs = torch.tensor([[-3.0, -2.0], [-2.0, -1.0], [-1.0, -3.0],
                              [-0.5, -0.7]], requires_grad=True)
    gates = torch.zeros(4, 2, 1, requires_grad=True)
    reference = torch.tensor([-1.1, -.2], requires_grad=True)
    advantage = torch.tensor(2.0, requires_grad=True)
    policy, kl, weights = response_loss(log_probs, gates.unbind(), advantage, reference)
    expected = torch.tensor([.5, .25, .125, .125])
    torch.testing.assert_close(weights, expected)
    policy_grad, gate_grad = torch.autograd.grad(policy, (log_probs, gates), retain_graph=True)
    torch.testing.assert_close(policy_grad, -expected[:, None].expand_as(log_probs))
    assert gate_grad[:3].abs().sum() > 0
    assert gate_grad[-1].abs().sum() == 0
    kl_grad, ref_grad = torch.autograd.grad(kl, (log_probs, reference), allow_unused=True)
    torch.testing.assert_close(kl_grad[:-1], torch.zeros_like(kl_grad[:-1]))
    assert kl_grad[-1].abs().sum() > 0 and ref_grad is None
    _, zero_kl, _ = response_loss(log_probs, gates.unbind(), advantage, log_probs[-1].detach())
    assert zero_kl.item() == 0


def test_fixed_depth_reward_and_fsdp_update(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    torch.manual_seed(12)
    config = load_config(ROOT / 'configs/rltt.json')
    record = dict(id='toy', problem_sha256='toy-hash', input_ids=[1, 11, 33],
                  messages=[{'content': 'Remember to put your answer on its own line after "Answer:".'}],
                  answer='17')
    responses = [GeneratedResponse([21, end], [4, 4], False, 0, 0) for end in (17, 18)]
    samples = [(record, index, response) for index, response in enumerate(responses)]

    class Tokenizer:
        def decode(self, tokens):
            return f'Answer: {tokens[-1]}'

    scored = score_samples(samples, Tokenizer(), config)
    assert [row['reward'] for row in scored] == [1.0, 0.0]
    responses[1].exit_depths[1] = 2
    with pytest.raises(RuntimeError, match='fixed-depth rollout'):
        score_samples(samples, Tokenizer(), config)
    responses[1].exit_depths[1] = 4

    backend = tiny_ouro(MODEL)
    reference = copy.deepcopy(backend)
    reference.model.eval().requires_grad_(False)
    model = backend.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    dist.init_process_group('gloo', init_method=(tmp_path / 'store').as_uri(), rank=0, world_size=1)
    try:
        engine = OuroRLTTEngine.__new__(OuroRLTTEngine)
        engine.rltt_config = config
        monkeypatch.setattr(FSDPEngine, '_build_module', lambda _: model)
        model = engine._build_module()
        engine.module = FullyShardedDataParallel(model, use_orig_params=True, device_id=torch.device('cpu'))
        engine.optimizer = torch.optim.AdamW(engine.module.parameters(), lr=1e-3)
        engine.optimizer_config = FSDPOptimizerConfig(clip_grad=float('inf'))
        engine.scaler = None
        engine._qat_enabled = False
        engine.train_mode = nullcontext
        device = torch.device('cpu')
        advantages = group_advantages(torch.tensor([[1., 0.]]))
        batch = reference_batch(samples, advantages, reference, config, device)
        old_gate = model.model.early_exit_gate.weight.detach().clone()
        metrics = train_rltt_batch(engine, batch, .001, device)
        assert abs(metrics['final_loop_kl']) < 1e-8
        assert not torch.equal(model.model.early_exit_gate.weight, old_gate)
        assert all(parameter.grad is None for parameter in reference.model.parameters())
        assert abs(sum(metrics['mean_exit_pdf']) - 1.0) < 1e-6
    finally:
        dist.destroy_process_group()
