import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import run


class RunEntryTests(unittest.TestCase):
    def test_mixed_profiles_switch_dataset_and_only_launch_training(self):
        for dataset in ('ACM','DBLP','IMDB'):
            config=json.loads((run.CONFIG.parent/(dataset.lower()+'_raw_mixed.json')).read_text())
            cmd=run.commands(config,Path('runs/example'))
            self.assertEqual(set(cmd),{'train'})
            self.assertIn('./data/raw_mixed_v2/'+dataset+'/seed_42',cmd['train'])
            self.assertNotIn('--resume',cmd['train'])
        import contextlib,io
        for attack in ('clean','degree-mixed','metapath-dice'):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                run.main(['train','--data','mixed','--attack',attack,'--dry-run'])
            self.assertIn('./data/raw_attacks_v3/'+attack+'/ACM/seed_42',out.getvalue())
        with patch.object(run.subprocess,'call') as call:
            self.assertEqual(run.main(['train','--data','mixed','--dataset','DBLP','--dry-run']),0)
            call.assert_not_called()
        with self.assertRaises(SystemExit):
            run.main(['all','--data','mixed','--dry-run'])

    def setUp(self):
        self.config = json.loads(run.CONFIG.read_text(encoding='utf-8'))

    def test_commands_preserve_arguments_and_link_stages(self):
        folder=Path('D:/project with spaces/runs/example')
        cmds=run.commands(self.config,folder)
        self.assertEqual(cmds['train'][cmds['train'].index('--ckpt_path')+1],str(folder/'model.pt'))
        self.assertEqual(cmds['retrieve'][cmds['retrieve'].index('--checkpoint')+1],str(folder/'model.pt'))
        self.assertEqual(cmds['boundary'][cmds['boundary'].index('--source')+1],str(folder/'retrieval'))
        self.assertIn('--no_intent_loss',cmds['train'])
        self.assertNotIn('--resume',cmds['train'])

    def test_dry_run_no_writes_or_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)), patch.object(run.subprocess,'call') as call:
            run.main(['all','--dry-run'])
            self.assertFalse((Path(tmp)/'runs').exists());call.assert_not_called()

    def test_failure_stops_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)), patch.object(run.subprocess,'call',return_value=7) as call:
            self.assertEqual(run.main(['all','--run','failed']),7)
            self.assertEqual(call.call_count,1)
            state=json.loads((Path(tmp)/'runs/failed/state.json').read_text())
            self.assertEqual(state['stages']['train']['status'],'failed')

    def test_completed_run_skips_without_retraining_and_rejects_changed_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)):
            def fake_call(cmd,cwd):
                if 'train_ig.py' in cmd:
                    Path(cmd[cmd.index('--ckpt_path')+1]).write_bytes(b'model')
                else:
                    dest=Path(cmd[cmd.index('--output')+1]);dest.mkdir()
                    report={'status':'complete','baseline_all_predictions_match':True}
                    (dest/'summary.json').write_text(json.dumps(report))
                return 0
            with patch.object(run.subprocess,'call',side_effect=fake_call) as call:
                run.main(['all','--run','example'])
                self.assertEqual(call.call_count,3)
                run.main(['all','--run','example'])
                self.assertEqual(call.call_count,3)
                (Path(tmp)/'runs/example/model.pt').write_bytes(b'changed')
                with self.assertRaises(ValueError):run.main(['all','--run','example'])

    def test_refuses_path_traversal(self):
        with self.assertRaises(SystemExit):run.main(['all','--run','../escape','--dry-run'])


if __name__=='__main__':unittest.main()
