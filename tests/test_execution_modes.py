"""The default must keep real early stopping and the full teacher distribution."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ep_loop.checkpointing import validate_resume_config
from ep_loop.config import DEFAULT_CONFIG, load_config, validate_config, validate_training_config
from ep_loop.data import RANDOM_PROMPT_SAMPLING
from ep_loop.execution import execution_mode

ROOT=Path(__file__).resolve().parents[1]


class ExecutionModeTests(unittest.TestCase):
    def test_default_and_optional_profiles_are_explicit(self):
        for path,mode,backend,k in [
            (DEFAULT_CONFIG,'hf_rad_opd','vllm-rlt',None),
            (ROOT/'configs/hf_dynamic_js.json','hf_dynamic','hf',None),
            (ROOT/'configs/e_dynamic_js_vllm_top20.json','vllm_top20','vllm',20),
            (ROOT/'configs/e_dynamic_js_hf_top20.json','hf_top20','hf',20),
        ]:
            config=validate_config(load_config(path))
            self.assertEqual(execution_mode(config),mode)
            self.assertEqual(config['implementation']['rollout_backend'],backend)
            self.assertEqual(config['algorithm']['teacher_top_k'],k)
        default=load_config(DEFAULT_CONFIG)
        self.assertEqual(default['algorithm']['teacher_distribution'],'full_vocab')
        self.assertEqual(default['algorithm']['student_policy'],'ragged')
        self.assertIsNone(default['algorithm']['student_loops'])

    def test_approximation_cannot_be_labeled_as_the_full_default(self):
        config=load_config(DEFAULT_CONFIG)
        config['algorithm'].update(teacher_top_k=20,teacher_distribution='top20_original_mass_uniform_tail')
        with self.assertRaisesRegex(ValueError,'full-vocabulary'):
            validate_config(config)
        config=load_config(ROOT/'configs/e_dynamic_js_vllm_top20.json')
        config['implementation']['rollout_backend']='hf'
        with self.assertRaisesRegex(ValueError,'rollout_backend=vllm'):
            validate_config(config)

    def test_historical_explicit_approximation_keeps_its_identity(self):
        config=load_config(ROOT/'configs/e_dynamic_js_vllm_top20.json')
        del config['implementation']['execution_mode']
        self.assertEqual(execution_mode(validate_config(config)),'vllm_top20')
        config['implementation']['rollout_backend']='hf'
        self.assertEqual(execution_mode(validate_config(config)),'hf_top20')

    def test_only_verl_training_configs_are_runnable(self):
        for name, backend in (('loopopd', 'vllm'), ('rad_opd_pilot', 'vllm-rlt')):
            config = validate_training_config(load_config(ROOT / 'configs' / f'{name}.json'))
            self.assertEqual(config['implementation']['training_backend'], 'verl')
            self.assertEqual(config['implementation']['rollout_backend'], backend)
            self.assertEqual(config['implementation']['teacher_backend'], 'hf')
        for name in ('vllm_fixed_top_n', 'hf_dynamic_js'):
            config = validate_config(load_config(ROOT / 'configs' / f'{name}.json'))
            with self.assertRaisesRegex(ValueError, 'Training uses verl'):
                validate_training_config(config)

    def test_training_defaults_to_sequential_and_legacy_resume_keeps_random(self):
        for name in ('loopopd', 'rad_opd_top16', 'rad_opd_quick'):
            config_path = ROOT / 'configs' / f'{name}.json'
            with self.subTest(config=name):
                fresh = validate_training_config(load_config(config_path))
                self.assertEqual(fresh['data']['prompt_sampling'], 'sequential')

        saved = load_config(ROOT / 'configs/rad_opd_top16.json')
        self.assertNotIn('prompt_sampling', saved['data'])
        with TemporaryDirectory() as directory:
            (Path(directory) / 'run_config.json').write_text(json.dumps(saved))
            resumed = validate_training_config(load_config(ROOT / 'configs/rad_opd_top16.json'), resume=directory)
        self.assertEqual(resumed['data']['prompt_sampling'], RANDOM_PROMPT_SAMPLING)
        validate_resume_config(saved, resumed, 2)
        resumed['data']['prompt_sampling'] = 'sequential'
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            validate_resume_config(saved, resumed, 2)

    def test_short_pool_sets_training_rollout_budget(self):
        for path, expected in (
            ('data/rad_opd/short_train.jsonl', 4096),
            (str(ROOT / 'data/rad_opd/short_train_8k.jsonl'), 8192),
            ('data/rad_opd/train.jsonl', 2048),
        ):
            with self.subTest(train_path=path):
                config = load_config(ROOT / 'configs/rad_opd_short_steering_formal.json')
                config['data']['train_path'] = path
                config['rollout']['max_new_tokens'] = 2048
                eval_limit = config['evaluation']['max_new_tokens']
                resolved = validate_training_config(config)
                self.assertEqual(resolved['rollout']['max_new_tokens'], expected)
                self.assertEqual(resolved['evaluation']['max_new_tokens'], eval_limit)

    def test_short_pool_resume_matches_checkpoint_rollout_budget(self):
        original = load_config(ROOT / 'configs/rad_opd_short_steering_formal.json')
        original['data']['train_path'] = 'data/rad_opd/short_train_8k.jsonl'
        for saved_limit in (4096, 8192):
            with self.subTest(saved_limit=saved_limit), TemporaryDirectory() as directory:
                saved = deepcopy(original)
                saved['rollout']['max_new_tokens'] = saved_limit
                checkpoint = Path(directory) / 'run_config.json'
                checkpoint.write_text(json.dumps(saved))
                resumed = validate_training_config(deepcopy(original), resume=directory)
                self.assertEqual(resumed['rollout']['max_new_tokens'], saved_limit)
                validate_resume_config(saved, resumed, 2)

    def test_fast_evaluator_default_delegates_before_loading_vllm(self):
        from scripts.evaluate_fastpath import main
        arguments=['evaluate_fastpath.py','--data','unused.jsonl','--output','unused_output.jsonl',
                   '--gpus','3,2','--device','cpu','--smoke']
        with patch.object(sys,'argv',arguments),patch('os.execve') as replace:
            main()
        executable,command,environment=replace.call_args.args
        self.assertEqual(executable,sys.executable)
        self.assertTrue(command[2].endswith('evaluate_stage_distillation.py'))
        self.assertEqual(environment['CUDA_VISIBLE_DEVICES'],'3')
        self.assertIn('--smoke',command)


if __name__=='__main__':
    unittest.main()
