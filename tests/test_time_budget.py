"""Bounded experiment cleanup and complete-checkpoint recovery markers."""
from importlib.util import find_spec
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from ep_loop.process_control import process_record,terminate_experiment

ROOT=Path(__file__).resolve().parents[1]


class TimeBudgetTests(unittest.TestCase):
    def test_cleanup_only_signals_owned_process_tree(self):
        code="import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); print(p.pid,flush=True); time.sleep(30)"
        with subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,text=True) as root,\
                subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']) as unrelated:
            try:
                child=int(root.stdout.readline())
                rows=terminate_experiment(root.pid,grace_seconds=.2)
                self.assertIn(root.pid,{row['pid'] for row in rows})
                self.assertIn(child,{row['pid'] for row in rows})
                self.assertNotIn(unrelated.pid,{row['pid'] for row in rows})
                root.wait(timeout=3)
                self.assertIsNone(unrelated.poll())
                state=process_record(child)
                self.assertTrue(state is None or state['state']=='Z')
            finally:
                if root.poll() is None:root.kill()
                unrelated.terminate();unrelated.wait(timeout=3)

    def test_watchdog_stops_before_budget_and_lists_complete_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            panel=Path(directory)/'panel';panel.mkdir()
            checkpoint=Path(directory)/'case_endpoint/ours/checkpoints/update_000001'
            checkpoint.mkdir(parents=True)
            (checkpoint/'checkpoint.complete.json').write_text('{"resumable":true}\n')
            with subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']) as root:
                command=[sys.executable,str(ROOT/'scripts/watch_run_budget.py'),'--pid',str(root.pid),
                         '--hours',str(1/3600),'--started-monotonic',str(time.monotonic()),
                         '--panel',str(panel),'--output-root',directory,'--run-prefix','case']
                subprocess.run(command,check=True,timeout=5)
                root.wait(timeout=3)
            report=json.loads((panel/'time_budget.json').read_text())
            self.assertEqual(report['state'],'stopped_at_time_budget')
            self.assertEqual(report['complete_checkpoints'],[str(checkpoint)])

    @unittest.skipUnless(find_spec('verl'), 'requires verl')
    def test_latest_follows_complete_verl_checkpoints_and_preserves_exports(self):
        import torch
        from ep_loop.fastpath.verl_training import save_update

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoints = output / 'checkpoints'
            permanent = checkpoints / 'update_000016'
            latest = checkpoints / 'latest'

            def save_checkpoint(path, global_step):
                self.assertFalse((checkpoints / f'update_{global_step:06d}').exists())
                Path(path).mkdir()
                (Path(path) / 'optim_world_size_1_rank_0.pt').touch()

            engine = SimpleNamespace(checkpoint_manager=SimpleNamespace(), scaler=None,
                                     save_checkpoint=Mock(side_effect=save_checkpoint))
            rng, generator = random.Random(42), torch.Generator()
            save_update(engine, output, {}, 16, 'data', rng, generator, True)
            self.assertEqual(latest.resolve(), permanent)
            marker = json.loads((latest / 'checkpoint.complete.json').read_text())
            self.assertTrue(marker['resumable'])
            self.assertEqual(marker['completed_updates'], 16)
            self.assertIn('hf_model', engine.checkpoint_manager.checkpoint_save_contents)
            for name in ('optim_world_size_1_rank_0.pt', 'sampling_state.pt', 'run_config.json'):
                self.assertTrue((latest / name).is_file(), name)

            save_update(engine, output, {}, 17, 'data', rng, generator, False)
            previous = checkpoints / 'update_000017'
            self.assertEqual(latest.resolve(), previous)
            engine.save_checkpoint.side_effect = OSError('disk write failure')
            with self.assertRaisesRegex(OSError, 'disk write failure'):
                save_update(engine, output, {}, 18, 'data', rng, generator, False)
            self.assertEqual(latest.resolve(), previous)
            self.assertTrue((latest / 'checkpoint.complete.json').is_file())

            engine.save_checkpoint.side_effect = save_checkpoint
            save_update(engine, output, {}, 18, 'data', rng, generator, False)
            self.assertEqual(latest.resolve(), checkpoints / 'update_000018')
            self.assertTrue((permanent / 'checkpoint.complete.json').is_file())
            self.assertFalse(previous.exists())
            self.assertEqual(engine.checkpoint_manager.checkpoint_save_contents, ['model', 'optimizer', 'extra'])


if __name__=='__main__':unittest.main()
