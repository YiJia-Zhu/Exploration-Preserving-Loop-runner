"""Checks for RA's sampled KV route and alternating objective."""
from contextlib import nullcontext
from pathlib import Path

import torch

from ep_loop.fastpath.ra_training import ra_forward, train_ra_batch
from ep_loop.ouro import tiny_ouro
from ep_loop.ragged_aware import exit_probabilities, global_prior_kl, poisson_prior, sampled_ragged_states


MODEL = Path(__file__).resolve().parents[1] / 'models/Ouro-1.4B-Thinking'


def test_depth_major_ragged_sampling_matches_serial_ragged_cache():
    torch.set_num_threads(2)
    torch.manual_seed(21)
    backend = tiny_ouro(MODEL)
    backend.model.eval()
    inputs = torch.tensor([[1, 15, 24, 9, 11, 63]])
    draws = torch.tensor([[1., .001, .999, .3, .001, .999]])
    expected_states, expected_depths = [], []
    cache = None
    with torch.no_grad():
        for position, draw in enumerate(draws[0].tolist()):
            trace = backend.trace(inputs[:, position:position + 1], 4, cache, True,
                                  endpoint='ragged', exit_threshold=draw)
            expected_states.append(trace.states[-1][0, -1])
            expected_depths.append(len(trace.states))
            cache = trace.cache
        states, depths = sampled_ragged_states(backend, inputs, 4, draws)
        assert depths.tolist() == expected_depths
        assert len(set(expected_depths)) > 1
        torch.testing.assert_close(states, torch.stack(expected_states), rtol=4e-4, atol=5e-6)
        _, shallow = sampled_ragged_states(backend, inputs, 4, torch.zeros_like(draws))
        assert shallow[0].item() == 1


def test_microbatch_global_kl_gradient_matches_one_batch():
    generator = torch.Generator().manual_seed(41)
    gates = torch.rand(4, 7, 1, generator=generator, requires_grad=True)
    probabilities = exit_probabilities(gates.unbind())
    prior = poisson_prior(4, 2.1)
    torch.testing.assert_close(prior, torch.tensor([.315370, .331139, .231797, .121694]), atol=1e-6, rtol=0)
    whole = probabilities.mean(dim=1)
    exact, _ = global_prior_kl(whole, prior)
    gradient, = torch.autograd.grad(exact, gates, retain_graph=True)
    _, prior_gradient = global_prior_kl(whole.detach(), prior)
    split = sum((part.sum(dim=1) * prior_gradient).sum() / 7 for part in probabilities.split([2, 5], dim=1))
    accumulated, = torch.autograd.grad(split, gates)
    torch.testing.assert_close(gradient, accumulated)


class TinyEngine:
    def __init__(self):
        model = tiny_ouro(MODEL).model
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.1)

        class Wrapper(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.module = model

            def forward(self, *args):
                return ra_forward(self.module, *args, loops=4, precision='none',
                                  chunk_size=2, checkpoint_readout=True)

        self.module = Wrapper()

    def train_mode(self):
        return nullcontext()

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()

    def optimizer_step(self):
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float('inf'))
        self.optimizer.step()
        return norm


def test_ragged_update_does_not_move_gate_with_adamw_momentum():
    torch.set_num_threads(2)
    torch.manual_seed(32)
    engine = TinyEngine()
    gate = engine.model.model.early_exit_gate.weight
    backbone = engine.model.model.embed_tokens.weight
    gate_before = gate.detach().clone()
    batch = [(torch.tensor([[1, 7, 8]]), torch.tensor([8, 9])),
             (torch.tensor([[1, 11, 12, 13]]), torch.tensor([12, 13, 14]))]
    prior, rng = poisson_prior(4, 2.1), torch.Generator().manual_seed(31)
    dense = train_ra_batch(engine, batch, 'dense', .05, prior, rng)
    assert dense['global_prior_kl'] is not None and dense['loss_tokens'] == 5
    assert not torch.equal(gate, gate_before)
    gate_after_dense = gate.detach().clone()
    backbone_after_dense = backbone.detach().clone()
    ragged = train_ra_batch(engine, batch, 'ragged', .05, prior, rng)
    assert ragged['global_prior_kl'] is None and ragged['loss_tokens'] == 5
    torch.testing.assert_close(gate, gate_after_dense, rtol=0, atol=0)
    assert gate.grad is None
    assert not torch.equal(backbone, backbone_after_dense)
