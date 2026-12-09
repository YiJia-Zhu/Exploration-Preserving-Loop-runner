"""Periodic evaluation, model-only persistence, and distributed RNG isolation."""
from datetime import timedelta
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ep_loop.config import load_config,validate_config
from ep_loop.fastpath.checkpoints import checkpoint_due,save_split_checkpoint
from ep_loop.fastpath.evaluation import (evaluation_due,evaluation_datasets,evaluate_checkpoint,
                                         run_periodic_evaluation)
from ep_loop.reproducibility import capture_rng_state

ROOT=Path(__file__).resolve().parents[1]


class TinyModel(torch.nn.Linear):
    def save_pretrained(self,folder,safe_serialization=True):
        from safetensors.torch import save_file
        save_file(self.state_dict(),str(Path(folder)/'model.safetensors'))
        (Path(folder)/'config.json').write_text('{}')


def config():
    settings = load_config(ROOT/'configs/vllm_fixed_top_n_current.json')
    settings['implementation']['save_every_updates'] = 5
    settings['evaluation']['every_updates'] = 5
    return settings


class ClosingResource:
    def __init__(self):self.pending=[];self.closed=False
    def close(self):self.closed=True


def distributed_evaluation(rank,directory,fail):
    torch.set_num_threads(1);torch.manual_seed(42+rank)
    dist.init_process_group('gloo',init_method='file://'+str(Path(directory)/'rendezvous'),
        rank=rank,world_size=2,timeout=timedelta(seconds=20))
    model=TinyModel(2,2);optimizer=torch.optim.AdamW(model.parameters())
    student=SimpleNamespace(model=model,device=torch.device('cpu'))
    batcher=ClosingResource();teacher=ClosingResource();teacher.model=model
    data=random.Random(42+rank);generator=torch.Generator().manual_seed(43+rank)
    before=capture_rng_state('cpu');saved_data=data.getstate();saved_rollout=generator.get_state()
    def evaluate(*args,**kwargs):
        assert rank==0 and batcher.closed and teacher.closed
        random.random();np.random.rand();torch.rand(());data.random();torch.rand((),generator=generator)
        if fail:raise ValueError('intentional evaluator failure')
        return dict(status='completed',results={})
    try:
        with patch.dict('os.environ',CUDA_VISIBLE_DEVICES='4,5'), \
             patch('ep_loop.fastpath.evaluation.evaluate_checkpoint',side_effect=evaluate):
            try:
                result=run_periodic_evaluation(config(),directory,5,student,optimizer,batcher,teacher,
                    'cpu',data,generator,rank,2,dist.group.WORLD,ROOT)
                assert not fail and result['status']=='completed'
            except RuntimeError as error:
                assert fail and 'intentional evaluator failure' in str(error)
        after=capture_rng_state('cpu')
        assert before['python_rng']==after['python_rng'] and before['numpy_rng']==after['numpy_rng']
        assert torch.equal(before['torch_rng'],after['torch_rng'])
        assert data.getstate()==saved_data and torch.equal(generator.get_state(),saved_rollout)
        assert batcher.closed and teacher.closed
        (Path(directory)/f'rank{rank}.ok').write_text('ok')
    finally:dist.destroy_process_group()


class PeriodicEvaluationTests(unittest.TestCase):
    def test_default_fixed_profiles_evaluate_every_sixteen_and_resume_only_at_final(self):
        for name in ('vllm_fixed_top_n','vllm_fixed_top_n_current','vllm_fixed_d_loopopd','vllm_fixed_endpoint'):
            c=validate_config(load_config(ROOT/'configs'/f'{name}.json'))
            self.assertEqual(c['implementation']['checkpoint_layout'],'model_only')
            self.assertFalse(c['implementation']['save_optimizer'])
            self.assertTrue(c['implementation']['save_final_resume'])
            self.assertEqual(c['implementation']['save_every_updates'],16)
            self.assertEqual(c['evaluation']['every_updates'],16)
            self.assertEqual([i for i in range(1,37) if evaluation_due(c,i,36)],[16,32,36])
            self.assertEqual([i for i in range(1,37) if checkpoint_due(c['implementation'],i,36)[0]],
                             [16,32,36])
            self.assertEqual([i for i in range(1,37) if checkpoint_due(c['implementation'],i,36)[1]],
                             [36])
        c=load_config(ROOT/'configs/hf_shared_ep_d_loopopd.json')
        self.assertEqual(validate_config(c)['evaluation']['every_updates'],0)

    def test_model_only_does_not_call_torch_save_or_create_resume_files(self):
        c=config();model=TinyModel(2,2)
        student=SimpleNamespace(model=model,source_filenames=(),device=torch.device('cpu'))
        with tempfile.TemporaryDirectory() as directory,patch('ep_loop.fastpath.checkpoints.torch.save') as save:
            for update in (5,10):
                save_split_checkpoint(directory,student,None,None,update,c,None,None,0,1,ROOT,
                                      save_model=True,save_resume=False)
            save.assert_not_called()
            root=Path(directory)
            self.assertFalse((root/'resume').exists())
            self.assertEqual(len(list((root/'checkpoints').glob('update_*'))),2)
            for marker in root.glob('checkpoints/update_*/checkpoint.complete.json'):
                self.assertFalse(json.loads(marker.read_text())['resumable'])
            self.assertFalse(list(root.rglob('*.pt')))

    def test_evaluation_uses_saved_weights_and_normal_inference_for_each_dataset(self):
        c=config();commands=[]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint=root/'checkpoint';checkpoint.mkdir()
            (checkpoint/'checkpoint.complete.json').write_text('{"completed_updates":5}')
            tasks=[]
            for name in ('suite_a','suite_b'):
                path=root/(name+'.jsonl')
                path.write_text(json.dumps(dict(id=name,problem='1+1?',answer='2'))+'\n')
                tasks.append(dict(name=name,path=str(path),expected_examples=1))
            c['evaluation']['datasets']=tasks
            def run(command,**kwargs):
                commands.append(command)
                task=json.loads(Path(command[command.index('--config')+1]).read_text())
                self.assertFalse(task['implementation']['vllm_rollout_ngram'])
                self.assertEqual(task['evaluation']['every_updates'],0)
                self.assertNotIn('RANK',kwargs['env'])
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'4,5')
                output=Path(command[command.index('--output')+1]);output.write_text('{"text":"answer","response_tokens":3}\n')
                output.with_suffix('.summary.json').write_text(json.dumps(dict(checkpoint=str(checkpoint.resolve()),
                    speculative_config=None,results={'fixed_2':dict(accuracy=1.,response_tokens=3,mean_response_tokens=3.)})))
            with patch.dict('os.environ',RANK='0',WORLD_SIZE='2'), \
                 patch('ep_loop.fastpath.evaluation.subprocess.run',side_effect=run):
                report=evaluate_checkpoint(c,checkpoint,root/'evaluation',['4','5'],ROOT)
            self.assertEqual(report['status'],'completed')
            self.assertEqual(set(report['results']),{'suite_a','suite_b'})
            self.assertEqual(len(commands),2)
            self.assertEqual(json.loads((root/'evaluation/status.json').read_text())['completed_updates'],5)

    def test_dataset_names_cannot_escape_the_evaluation_directory(self):
        c=config()
        c['evaluation']['datasets']=[dict(name='../outside',path='unused')]
        with self.assertRaisesRegex(ValueError,'safe'):evaluation_datasets(c,ROOT)
        c=config();c['evaluation']['every_updates']=3
        with self.assertRaisesRegex(ValueError,'multiple'):validate_config(c)
        c=config();c['implementation']['save_optimizer']=True
        with self.assertRaisesRegex(ValueError,'save_optimizer=false'):validate_config(c)
        c=config();c['implementation']['save_final_resume']='true'
        with self.assertRaisesRegex(ValueError,'save_final_resume must be boolean'):validate_config(c)

    def test_existing_resume_can_change_output_and_evaluation_cadence(self):
        import copy
        from ep_loop.checkpointing import validate_resume_config
        saved=config()
        saved['evaluation'].pop('every_updates')
        saved['implementation'].update(checkpoint_layout='split',save_optimizer=True,
            write_rollout_text=True,write_rollout_records=True)
        saved['implementation'].pop('save_final_resume',None)
        current=copy.deepcopy(saved)
        current['evaluation']['every_updates']=5
        current['implementation'].update(checkpoint_layout='model_only',save_optimizer=False,
            save_final_resume=True,write_rollout_text=False,write_rollout_records=False)
        validate_resume_config(saved,current,10)
        current['optimization']['learning_rate']*=2
        with self.assertRaisesRegex(ValueError,'unchanged'):validate_resume_config(saved,current,10)

    def test_two_ranks_evaluate_once_and_restore_all_random_streams(self):
        for fail in (False,True):
            with tempfile.TemporaryDirectory() as directory:
                mp.spawn(distributed_evaluation,args=(directory,fail),nprocs=2,join=True)
                self.assertTrue(all((Path(directory)/f'rank{r}.ok').exists() for r in (0,1)))

if __name__=='__main__':unittest.main()
