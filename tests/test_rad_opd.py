"""Semantic checks for the physically ragged cache and its differentiable replay."""
import copy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ep_loop.config import DEFAULT_CONFIG, load_config, validate_config
from ep_loop.evaluation_data import rad_pass_metrics
from ep_loop.inference import GeneratedResponse, generate
from ep_loop.objective import DistillationObjective
from ep_loop.ouro import OuroBackend, tiny_ouro
from ep_loop.ragged import ReplayRoundKV, replay_trace, sample_training_threshold


ROOT = Path(__file__).resolve().parents[1]


class RadOpdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(23)
        cls.template = tiny_ouro(ROOT / 'models/Ouro-1.4B-Thinking')

    def backend(self):
        return OuroBackend(copy.deepcopy(self.template.model), 'none')

    def test_mixed_depth_replay_matches_rollout_with_physical_aliases(self):
        backend = self.backend()
        backend.model.eval()
        seq = torch.tensor([[1, 19, 31, 42, 54, 66, 78]])
        prompt = 3
        exits = [4, 1, 4, 2, 3]
        states = []
        cache = None
        with torch.no_grad():
            for offset, depth in enumerate(exits):
                ids = seq[:, :prompt] if offset == 0 else seq[:, prompt+offset-1:prompt+offset]
                call = 0

                def stop(hidden):
                    nonlocal call
                    call += 1
                    return hidden.new_full((*hidden.shape[:2], 1), 100. if call == depth else -100.)

                with patch.object(backend.model.model.early_exit_gate, 'forward', side_effect=stop):
                    trace = backend.trace(ids, 4, cache, True, 'ragged', .5)
                self.assertEqual(len(trace.states), depth)
                self.assertEqual(trace.backfill_token_loops, 0)
                states.append(trace.states[-1][0, -1])
                cache = trace.cache
            self.assertEqual(cache.physical_slots, (prompt-1)*4+sum(exits))
            self.assertTrue(all(buffer.size == cache.physical_slots for buffer in cache.keys + cache.values))
            # The first decode input stops at 1. All deeper lanes point to its single slot.
            self.assertEqual(len({int(index.value()[prompt]) for index in cache.indices}), 1)
            selected = replay_trace(backend, seq, 4, prompt-1, torch.tensor(exits)).states[0]
            torch.testing.assert_close(selected, torch.stack(states), rtol=3e-4, atol=3e-6)

    def test_ragged_threshold_one_matches_dense_and_counts_prefill(self):
        backend = self.backend()
        expected = [41, 52, 63, 74]
        ids = [1, 19, 31]
        outcomes = {}
        for policy in ('fixed', 'ragged'):
            with patch('ep_loop.inference.sample_token', side_effect=[torch.tensor(t) for t in expected]):
                outcomes[policy] = generate(backend, ids, 4, 4, 1., 1., torch.Generator(),
                                            endpoint=policy, exit_threshold=1.)
        for info in outcomes.values():
            self.assertEqual(info.exit_depths, [4]*4)
            self.assertEqual(info.physical_kv_token_slots, 24)
        with torch.no_grad():
            backend.model.eval()
            ids = torch.tensor([ids+expected[:-1]])
            dense = backend.trace(ids, 4).states[-1][:, -1]
            ragged = backend.trace(ids[:, :3], 4, use_cache=True, endpoint='ragged', exit_threshold=1.)
            for pos in range(3, ids.shape[1]):
                ragged = backend.trace(ids[:, pos:pos+1], 4, ragged.cache, True, 'ragged', 1.)
            torch.testing.assert_close(ragged.states[-1][:, -1], dense, rtol=3e-4, atol=3e-6)

    def test_ragged_changes_depth_without_backfilling(self):
        backend = self.backend()
        backend.model.eval()
        gate = backend.model.model.early_exit_gate
        with torch.no_grad(), patch.object(gate, 'forward', side_effect=lambda x: x.new_full((*x.shape[:2], 1), 100.)):
            prefill = backend.trace(torch.tensor([[1, 19, 31]]), 4, use_cache=True,
                                    endpoint='ragged', exit_threshold=.5)
            shallow = backend.trace(torch.tensor([[42]]), 4, prefill.cache, True, 'ragged', .5)
        with torch.no_grad(), patch.object(gate, 'forward', side_effect=lambda x: x.new_full((*x.shape[:2], 1), -100.)):
            deep = backend.trace(torch.tensor([[54]]), 4, shallow.cache, True, 'ragged', .5)
        self.assertEqual([len(prefill.states), len(shallow.states), len(deep.states)], [4, 1, 4])
        self.assertEqual(deep.backfill_token_loops, 0)
        self.assertEqual(deep.executed_token_loops, 4)

    def test_fixed_budget_timing_does_not_stop_on_eos(self):
        backend = self.backend()
        eos, = backend.stop_token_ids
        for endpoint in ('fixed', 'ragged'):
            for ignore_eos, expected in ((False, [eos]), (True, [eos, 19, eos])):
                with patch('ep_loop.inference.sample_token', side_effect=map(torch.tensor, [eos, 19, eos])):
                    response = generate(backend, [1, 5, 7], 4, 3, 1., 1., torch.Generator(),
                                        endpoint=endpoint, exit_threshold=1., ignore_eos=ignore_eos)
                self.assertEqual(response.token_ids, expected)
                self.assertEqual(response.reached_eos, not ignore_eos)

    def test_sampled_repetition_stops_on_eighth_copy(self):
        backend = self.backend()
        pattern = [35, 36]
        with patch('ep_loop.inference.sample_token', side_effect=map(torch.tensor, pattern * 8)):
            response = generate(backend, [1, 5, 7], 4, 64, 1., 1., torch.Generator(),
                                endpoint='ragged', exit_threshold=1.)
        self.assertEqual(response.token_ids, pattern * 8)
        self.assertEqual(response.finish_reason, 'repetition')
        self.assertFalse(response.reached_eos)

    @unittest.skipUnless(find_spec('vllm_rlt'), 'requires vLLM-RLT')
    def test_rlt_stops_repetitive_requests_through_scheduler(self):
        from vllm_rlt import SamplingParams
        from vllm_rlt.core.scheduler import Scheduler
        from vllm_rlt.request import Request, RequestOutput
        from ep_loop.fastpath.rlt_server import install_repetition_stop

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.eos_token_ids = (2,)
        install_repetition_stop(scheduler, {'repeat': 0, 'fixed_budget': 16, 'eos': 0})
        for name, cap, pattern, reason in (
            ('repeat', 64, [8, 9] * 8, 'repetition'),
            ('fixed_budget', 16, [9] * 16, 'length'),
            ('eos', 64, [9] * 7 + [2], 'stop'),
        ):
            request = Request(name, [1, 5], SamplingParams(max_tokens=cap))
            for token in pattern[:-1]:
                self.assertFalse(scheduler._record_token(request, token, 4))
            self.assertTrue(scheduler._record_token(request, pattern[-1], 4))
            result = RequestOutput.from_request(request)
            self.assertEqual(result.token_ids, pattern)
            self.assertEqual(result.finish_reason, reason)

    def test_reused_kv_gradient_reaches_shallow_projection_unless_detached(self):
        for detach in (False, True):
            old = [torch.ones(1, 1, 2, 1, requires_grad=True) for _ in range(2)]
            current = [torch.full_like(value, 2, requires_grad=True) for value in old]
            cache = ReplayRoundKV(tuple(old), torch.tensor([[[[False], [True]]]]), detach)
            effective = cache.update(*current, 2)
            self.assertEqual([value.flatten().tolist() for value in effective], [[1, 2], [1, 2]])
            sum(value.sum() for value in effective).backward()
            for past, now in zip(old, current, strict=True):
                self.assertEqual(now.grad.flatten().tolist(), [0, 1])
                if detach:
                    self.assertIsNone(past.grad)
                else:
                    self.assertEqual(past.grad.flatten().tolist(), [1, 0])

    def test_checkpointed_objective_matches_gradients_and_freezes_gate(self):
        outputs = []
        for use_checkpoint in (False, True):
            student, teacher = self.backend(), self.backend()
            teacher.model.eval().requires_grad_(False)
            student.model.train()
            if use_checkpoint:
                student.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            a = validate_config(load_config(DEFAULT_CONFIG))['algorithm']
            objective = DistillationObjective(student, teacher, a, 2, use_checkpoint)
            response = torch.tensor([[1, 19, 31, 42, 54, 66, 78, 89]])
            loss, info = objective(response, 3, [4, 1, 4, 2, 3])
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(info['stop_loss'].item(), 0.)
            self.assertEqual(info['teacher_executed_loops'], 4)
            self.assertEqual(info['student_executed_token_loops'], 28)
            self.assertIsNone(student.model.model.early_exit_gate.weight.grad)
            self.assertFalse(student.model.model.early_exit_gate.weight.requires_grad)
            self.assertTrue(all(p.grad is None for p in teacher.model.parameters()))
            outputs.append((loss.detach(), [p.grad for p in student.model.parameters() if p.requires_grad]))
        torch.testing.assert_close(outputs[0][0], outputs[1][0])
        for eager, recomputed in zip(outputs[0][1], outputs[1][1], strict=True):
            torch.testing.assert_close(eager, recomputed, rtol=3e-4, atol=3e-6)

    def test_tau_schedule_and_pass_metrics(self):
        tau = load_config(DEFAULT_CONFIG)['algorithm']['rad_tau']
        sample = sample_training_threshold(tau, 42, 'abc', 5)
        self.assertEqual(sample, sample_training_threshold(tau, 42, 'abc', 5))
        self.assertTrue(.15 <= sample <= .4 or sample in tau['anchors'])
        self.assertEqual(sample_training_threshold({**tau, 'fixed': .2}, 42, 'abc', 6), .2)
        self.assertEqual(rad_pass_metrics({'a': [1, 0, 0, 0], 'b': [0]*4}),
                         {'p_at_1': .125, 'p_at_4': .5})
        self.assertIsNone(rad_pass_metrics({'a': [1]})['p_at_4'])

    def test_detects_first_eight_copy_repetition(self):
        from ep_loop.repetition import first_repetition_start

        self.assertEqual(first_repetition_start([9] * 8), 0)
        self.assertEqual(first_repetition_start([998, 999] + list(range(64)) * 8 + [999]), 2)
        self.assertIsNone(first_repetition_start([9] * 7))
        self.assertIsNone(first_repetition_start(list(range(65)) * 8))
        self.assertIsNone(first_repetition_start((list(range(16)) * 7 + [999]) * 2))

    @unittest.skipUnless(find_spec('verl'), 'requires verl')
    def test_verl_masks_repetitive_suffix_and_keeps_prefix_in_batch(self):
        from ep_loop.fastpath.verl_training import build_batch, select_training_prefixes
        from verl.utils import tensordict_utils as tu

        record = dict(id='question', input_ids=[1, 15, 27])
        iterations = [4, 1, 3]
        normal = GeneratedResponse([42, 39, 2], iterations, True, 0)
        repeated = GeneratedResponse([42, 39, 17] + [65, 66] * 8, iterations + [1] * 16,
                                     False, 0, finish_reason='repetition')
        generated = [(record, sample, repeated if sample == 0 else normal) for sample in range(16)]
        samples, lengths, starts = select_training_prefixes(generated, mask_repetitive_suffix=True)
        self.assertEqual(len(samples), 16)
        self.assertEqual(lengths, [3] * 16)
        self.assertEqual(starts, {('question', 0): 3})
        teacher = self.backend()
        teacher.model.eval()
        batch = build_batch(samples, teacher, 4, True, response_lengths=lengths)
        self.assertEqual(tu.get(batch, 'opd_response_count'), 16)
        self.assertEqual(batch['input_ids'][0].tolist(), [1, 15, 27, 42, 39])
        self.assertEqual(batch['exit_depths'][0].tolist(), iterations)
        self.assertEqual(len(batch['teacher_states'][0]), 3)
        self.assertEqual(batch['loss_mask'].sum().item(), 48)
        self.assertEqual(len(repeated.token_ids), 19)

        empty = GeneratedResponse([65] * 8, [4] + [1] * 7, False, 0, finish_reason='repetition')
        self.assertEqual(select_training_prefixes([(record, 0, empty)], True), ([], [], {('question', 0): 0}))

    @unittest.skipUnless(find_spec('verl'), 'requires verl')
    def test_verl_steered_teacher_and_forward_kl_mix_match_vocab_reference(self):
        from ep_loop.fastpath.verl_training import build_batch, reverse_kl

        teacher = self.backend()
        teacher.model.eval().requires_grad_(False)
        record = dict(id='question', input_ids=[1, 15, 27])
        response = GeneratedResponse([42, 39, 2], [4, 1, 3], True, 0)
        batch = build_batch([(record, 0, response)], teacher, 4, True, teacher_steering_weight=0.25)
        ids = batch['input_ids'][0].unsqueeze(0)
        trace = teacher.response_trace(ids, 4, len(record['input_ids']) - 1)
        logits4 = teacher.head(trace.states[-1])
        logits1 = teacher.head(trace.states[0])
        expected_logits = logits4 + 0.25 * (logits4 - logits1)
        targets = batch['teacher_states'][0]
        torch.testing.assert_close(teacher.head(targets), expected_logits)

        states = trace.states[0].detach().clone().requires_grad_()
        actual = reverse_kl(teacher, teacher.head, states, targets, 2, True, forward_kl_weight=0.10)
        log_p = teacher.head(states).log_softmax(-1)
        log_q = expected_logits.log_softmax(-1)
        reverse = torch.nn.functional.kl_div(log_q, log_p, reduction='none', log_target=True).sum(-1)
        forward = torch.nn.functional.kl_div(log_p, log_q, reduction='none', log_target=True).sum(-1)
        expected = 0.9 * reverse + 0.1 * forward
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), states)[0],
                                   torch.autograd.grad(expected.sum(), states)[0])

    @unittest.skipUnless(find_spec('verl'), 'requires verl')
    def test_verl_microbatches_match_opd_loss_and_gradients(self):
        from ep_loop.fastpath.verl_training import (
            FSDPEngine, OuroOPDEngine, build_batch, reverse_kl, student_topk_reverse_kl,
        )
        from torch.distributed import init_process_group, destroy_process_group
        from torch.distributed.fsdp import FullyShardedDataParallel
        from verl.utils.fsdp_utils import get_fsdp_wrap_policy
        from verl.workers.config import DistillationLossConfig, FSDPOptimizerConfig
        from verl.workers.engine.utils import prepare_micro_batches

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        init_process_group('gloo', init_method=(Path(directory.name) / 'store').as_uri(), rank=0, world_size=1)
        self.addCleanup(destroy_process_group)
        policy = DistillationLossConfig(loss_mode='k1', use_task_rewards=False, use_policy_gradient=True)
        for ragged, top_k in ((False, 0), (True, 0), (True, 16)):
            with self.subTest(ragged=ragged, top_k=top_k):
                path = DEFAULT_CONFIG if ragged else ROOT / 'configs/loopopd.json'
                config = load_config(path)
                # Two of the four configured responses survived rollout filtering.
                config['optimization'].update(mixed_precision='none', global_batch_size=4)
                teacher, student, reference = self.backend(), self.backend(), self.backend()
                teacher.model.eval().requires_grad_(False)
                with torch.no_grad():
                    teacher.model.lm_head.weight.mul_(1.1)
                for backend in (student, reference):
                    backend.model.train().gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={'use_reentrant': False})
                exits = ([4, 1, 3], [4]) if ragged else ([2, 2, 2], [2])
                samples = [(dict(input_ids=[1, 15, 27]), 0, GeneratedResponse([42, 39, 2], exits[0], True, 0, 0)),
                           (dict(input_ids=[1, 43]), 0, GeneratedResponse([2], exits[1], True, 0, 0))]
                batch = build_batch(samples, teacher, 4, ragged)
                microbatches, _ = prepare_micro_batches(batch)
                engine = OuroOPDEngine.__new__(OuroOPDEngine)
                engine.opd_config = config
                with patch.object(FSDPEngine, '_build_module', return_value=student.model):
                    model = engine._build_module()
                gate_parameters = tuple(model.model.early_exit_gate.parameters())
                gate_ids = {id(p) for p in gate_parameters}
                self.assertEqual([p.requires_grad for p in gate_parameters], [not ragged, not ragged])
                engine.module = FullyShardedDataParallel(
                    model, device_id=torch.device('cpu'), use_orig_params=True,
                    auto_wrap_policy=None if ragged else get_fsdp_wrap_policy(model),
                )

                def readout(backend, states, targets):
                    if top_k:
                        return student_topk_reverse_kl(backend, teacher.head, states, targets, 2, True,
                                                       top_k=top_k, policy_config=policy)
                    return reverse_kl(backend, teacher.head, states, targets, 2, True)

                actual = 0
                for row in microbatches:
                    loss, _ = engine.forward_step(row, readout, False)
                    loss.backward()
                    actual += loss.detach()
                if top_k:
                    losses = []
                    for record, _, response in samples:
                        ids = torch.tensor([record['input_ids'] + response.token_ids[:-1]])
                        first = len(record['input_ids']) - 1
                        depths = torch.tensor(response.exit_depths)
                        states = replay_trace(reference, ids, 4, first, depths).states[-1]
                        log_p, top_ids = reference.head(states).log_softmax(-1).topk(top_k)
                        with torch.no_grad():
                            teacher_states = teacher.response_trace(ids, 4, first).states[-1]
                            log_q = teacher.head(teacher_states).log_softmax(-1).gather(-1, top_ids)
                            old_log_p = log_p.detach()
                            advantages = old_log_p.softmax(-1) * (log_q - old_log_p)
                        losses.append(-(advantages * (log_p - old_log_p).exp()).sum(-1).mean())
                    expected = sum(losses) / len(losses)
                else:
                    objective = DistillationObjective(reference, teacher, config['algorithm'], 2)
                    expected = sum(objective(torch.tensor([record['input_ids'] + response.token_ids]),
                                             len(record['input_ids']), response.exit_depths if ragged else None)[0]
                                   for record, _, response in samples) / 2
                torch.testing.assert_close(actual, expected, atol=2e-7, rtol=3e-4)
                expected.backward()
                for parameter, target in zip(student.model.parameters(), reference.model.parameters(), strict=True):
                    if not ragged and id(parameter) in gate_ids:
                        self.assertIsNone(target.grad)
                        if parameter.grad is not None:
                            self.assertEqual(torch.count_nonzero(parameter.grad).item(), 0)
                    else:
                        torch.testing.assert_close(parameter.grad, target.grad, atol=3e-6, rtol=3e-4)
                if ragged:
                    self.assertTrue(all(p.grad is None for p in gate_parameters))
                self.assertTrue(all(p.grad is None for p in teacher.model.parameters()))

                if not top_k:
                    # Compare the first AdamW update with the unwrapped PyTorch objective.
                    opt = config['optimization']
                    optimizer_args = dict(lr=opt['learning_rate'], weight_decay=opt['weight_decay'],
                                          betas=tuple(opt['betas']))
                    engine.optimizer_config = FSDPOptimizerConfig(
                        **optimizer_args, clip_grad=float('inf'), override_optimizer_config={'eps': opt['eps']},
                    )
                    engine.optimizer = engine._build_optimizer(engine.module)
                    engine._qat_enabled = False
                    old_optimizer = torch.optim.AdamW(reference.model.parameters(), **optimizer_args, eps=opt['eps'])
                    initial = [param.detach().clone() for param in reference.model.parameters()]
                    torch.nn.utils.clip_grad_norm_(reference.model.parameters(), float('inf'))
                    old_optimizer.step()
                    engine.optimizer_step()
                    for param, target, before in zip(student.model.parameters(), reference.model.parameters(),
                                                     initial, strict=True):
                        if ragged or id(param) not in gate_ids:
                            torch.testing.assert_close(param.detach() - before, target.detach() - before,
                                                       atol=6e-8, rtol=2e-3)
                    if not ragged:
                        # Older fixed-depth checkpoints contain no AdamW state for the gate.
                        engine.optimizer.load_state_dict(old_optimizer.state_dict())

    @unittest.skipUnless(find_spec('verl') and torch.cuda.is_available(), 'requires verl and CUDA')
    def test_fp32_student_keeps_offloaded_teacher_readout_in_bf16(self):
        from ep_loop.fastpath.verl_training import FSDPEngine, OuroOPDEngine, student_topk_reverse_kl
        from verl.workers.config import DistillationLossConfig

        if not torch.cuda.is_bf16_supported():
            self.skipTest('requires CUDA BF16 support')
        config = load_config(DEFAULT_CONFIG)
        opt = config['optimization']
        teacher = self.backend()
        teacher.mixed_precision = opt['mixed_precision']
        teacher.model.cuda().eval().requires_grad_(False)
        student_model = self.backend().model.cuda().train()
        student_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

        observed = {}
        for name, module in (
            ('teacher_attention', teacher.model.model.layers[0].self_attn.q_proj),
            ('teacher_head', teacher.model.lm_head),
            ('student_attention', student_model.model.layers[0].self_attn.q_proj),
            ('student_head', student_model.lm_head),
        ):
            hook = module.register_forward_hook(
                lambda _module, _args, result, name=name: observed.setdefault(name, set()).add(result.dtype))
            self.addCleanup(hook.remove)

        ids = torch.tensor([[1, 15, 27, 42, 39]], device='cuda')
        depths = torch.tensor([4, 1, 3], device='cuda')
        targets = teacher.response_trace(ids, 4, 2).states[-1].cpu()
        teacher.model.cpu()
        teacher.model.lm_head.cuda()
        engine = OuroOPDEngine.__new__(OuroOPDEngine)
        engine.opd_config = config
        with patch.object(FSDPEngine, '_build_module', return_value=student_model):
            model = engine._build_module()
        policy = DistillationLossConfig(loss_mode='k1', use_task_rewards=False, use_policy_gradient=True)

        def readout(student, states, targets):
            return student_topk_reverse_kl(student, teacher.head, states, targets, 2, True,
                                           top_k=16, policy_config=policy)

        head = model.lm_head.weight
        before = head.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=opt['learning_rate'])
        model(ids, targets.cuda(), depths, readout).backward()
        optimizer.step()
        self.assertEqual(observed, dict(teacher_attention={torch.bfloat16}, teacher_head={torch.bfloat16},
                                        student_attention={torch.float32}, student_head={torch.float32}))
        self.assertEqual(head.dtype, torch.float32)
        self.assertEqual(head.grad.dtype, torch.float32)
        self.assertEqual(optimizer.state[head]['exp_avg'].dtype, torch.float32)
        self.assertFalse(torch.equal(before, head))
        self.assertIsNone(teacher.model.lm_head.weight.grad)

    def test_initial_thresholds_are_shared_by_questions_in_each_update(self):
        tau = load_config(DEFAULT_CONFIG)['algorithm']['rad_tau']
        initial = [.8, .6, .4, .3, .25, .2, .15]
        scheduled = {**tau, 'initial_thresholds': initial}
        for update, threshold in enumerate(initial):
            for fingerprint in ('a', 'b'):
                self.assertEqual(sample_training_threshold(scheduled, 42, fingerprint, update), threshold)
        self.assertEqual(sample_training_threshold(scheduled, 42, 'a', len(initial)),
                         sample_training_threshold(tau, 42, 'a', len(initial)))


if __name__ == '__main__':
    unittest.main()
