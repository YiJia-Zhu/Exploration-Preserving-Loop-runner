"""Question sampling, held-out isolation and transient teacher storage."""
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from ep_loop.data import sample_rollout_indices, split_training_records


class RolloutProtocolTests(unittest.TestCase):
    def test_all_pool_reserves_disjoint_reproducible_dev_questions(self):
        records = [dict(id=i) for i in range(1000)]
        first = split_training_records(records, None, 64, 64, 42)
        self.assertEqual(first, split_training_records(records, None, 64, 64, 42))
        self.assertEqual(len(first['train.jsonl']), 936)
        self.assertEqual(first['eval.jsonl'], first['dev.jsonl'])
        train = {r['id'] for r in first['train.jsonl']}
        dev = {r['id'] for r in first['dev.jsonl']}
        self.assertFalse(train & dev)
        self.assertEqual(train | dev, set(range(1000)))
        self.assertEqual([r['id'] for r in records], list(range(1000)))

    def test_numeric_subset_keeps_historical_split_and_seed_order(self):
        records = list(range(1000))
        shuffled = records.copy()
        random.Random(42).shuffle(shuffled)
        split = split_training_records(records, 256, 64, 32, 42)
        self.assertEqual(split['train.jsonl'], shuffled[:256])
        self.assertEqual(split['dev.jsonl'], shuffled[256:320])
        self.assertEqual(split['eval.jsonl'], shuffled[256:288])

    def test_batches_revisit_questions_and_resume_same_sampling_stream(self):
        rng = random.Random(42)
        batches = [sample_rollout_indices(rng, 1000, 32, start=None) for _ in range(100)]
        self.assertTrue(all(len(set(batch)) == 32 for batch in batches))
        draws = [i for batch in batches for i in batch]
        self.assertEqual(len(draws), 3200)
        self.assertLess(len(set(draws)), len(draws))
        state = rng.getstate()
        expected = sample_rollout_indices(rng, 1000, 32, start=None)
        resumed = random.Random()
        resumed.setstate(state)
        self.assertEqual(expected, sample_rollout_indices(resumed, 1000, 32, start=None))
        with self.assertRaisesRegex(ValueError, 'distinct questions'):
            sample_rollout_indices(rng, 31, 32, start=None)

    def test_sequential_batches_follow_file_order_and_resume_from_the_update(self):
        rng = random.Random(42)
        state = rng.getstate()
        draws = [index for step in range(8)
                 for index in sample_rollout_indices(rng, 128, 4, start=step * 4)]
        self.assertEqual(draws, list(range(32)))
        self.assertEqual(sample_rollout_indices(rng, 128, 4), draws[:4])
        self.assertEqual(sample_rollout_indices(rng, 128, 4, start=7 * 4), draws[-4:])
        self.assertEqual(sample_rollout_indices(rng, 10, 4, start=8), [8, 9, 0, 1])
        self.assertEqual(sample_rollout_indices(rng, 10, 4, start=12), [2, 3, 4, 5])
        self.assertEqual(rng.getstate(), state)
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            sample_rollout_indices(rng, 30, 4, start=-1)

    def test_rad_opd_requests_use_one_threshold_per_response(self):
        from ep_loop.config import load_config, validate_training_config
        from ep_loop.fastpath.rlt_rollout import generate_rlt_rollouts

        config = load_config(Path(__file__).resolve().parents[1] / 'configs/rad_opd_sequential.json')
        thresholds = [0.0, 0.1, 0.5, 1.0]
        route = config['algorithm']['rad_tau']
        route.update(fixed=None, per_rollout=thresholds[:3])
        with self.assertRaisesRegex(ValueError, 'one threshold'):
            validate_training_config(config)
        route['per_rollout'] = thresholds
        validate_training_config(config)

        records = [dict(id=str(i), problem_sha256=str(i), input_ids=[1, 2, 3]) for i in range(4)]
        expected = list(zip(thresholds, config['rollout']['sample_seeds'], strict=True))
        actor = MagicMock()
        actor.runtime = dict(kv_layout='last_exited', executed_loops=4)

        def responses(requests):
            self.assertEqual([(r['exit_threshold'], r['seed']) for r in requests], expected * len(records))
            for i, request in enumerate(requests):
                depth = i % len(thresholds) + 1
                yield i, dict(token_ids=[7, 2], exit_depths=[4, depth],
                              finish_reason='stop', executed_token_loops=4 * len(request['input_ids']) + depth), 0.1

        actor.iter_responses.side_effect = responses
        student = SimpleNamespace(stop_token_ids={2})
        with patch('ep_loop.fastpath.rlt_rollout.RltActor.from_release', return_value=actor), patch(
            'ep_loop.fastpath.rlt_rollout.record_gpu_memory'
        ):
            generated = generate_rlt_rollouts(student, 'snapshot', config, records, 0, None, '.', '0', MagicMock())
        self.assertEqual([response.exit_depths[1] for _, _, response, _ in generated], [1, 2, 3, 4] * len(records))

    def test_teacher_storage_uses_selected_volume_checks_space_and_cleans(self):
        from ep_loop.fastpath.teacher import teacher_readout_directory
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configured = root/'ram_volume'
            config = {'implementation':{'teacher_trace_dir':str(configured)}}
            with teacher_readout_directory(config, root/'output', 1024) as selected:
                path = Path(selected)
                self.assertEqual(path.parent, configured.resolve())
                (path/'transient').write_bytes(b'loop states')
            self.assertFalse(path.exists())
            with patch('ep_loop.fastpath.teacher.shutil.disk_usage', return_value=SimpleNamespace(free=1)):
                with self.assertRaisesRegex(RuntimeError, 'TEACHER_TRACE_DIR'):
                    teacher_readout_directory(config, root/'output', 1024)
            self.assertFalse(list(configured.glob('.teacher_readouts_*')))


if __name__ == '__main__':
    unittest.main()
