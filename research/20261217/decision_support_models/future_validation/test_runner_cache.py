"""Orchestration tests use fake stage outputs, never real model inference."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
import strict_run


def setup(root):
    base = root/'decision_support_models'; here = base/'future_validation'
    here.mkdir(parents=True)
    for kind in ['demand_state_model','alternative_arrival_model']:
        folder = base/kind/'artifacts'; folder.mkdir(parents=True)
        (folder/'training_report.json').write_text(json.dumps({'observation_cutoff':'2026-09-01'}))
    price = root/'hybrid_AI_model16/artifacts'; price.mkdir(parents=True)
    (price/'incremental_baseline.json').write_text(json.dumps({'training_cutoff':'2026-09-01'}))
    (price/'oof_predictions_model16.csv').write_text('oof')
    semantic = root/'semantic_feature_data'; semantic.mkdir()
    (semantic/'semantic_features.csv').write_text('features')
    (semantic/'semantic_manifest.json').write_text('{}')
    manual = root/'手動_data'; manual.mkdir()
    (manual/'master_artist.csv').write_text('manual')
    model = root/'frozen.joblib'; model.write_bytes(b'frozen')
    sources = []
    for name, time in [('source','2026-09-11 09:00'),('target','2026-09-13 09:00')]:
        folder = root/name; folder.mkdir()
        pd.DataFrame([dict(ticket_id='t', event_id='e', created_at_unix='', status='listing',
                           first_observed_at='2026-09-10 09:00', last_observed_at=time,
                           sold_at='', observation_state='active', first_observed_source='scrape_observed',
                           canonical_ticket_id='', price='12000')]).to_csv(folder/'a_master.csv',index=False)
        sources.append(folder)
    return base, here, model, sources


class RunnerTests(unittest.TestCase):
    def test_runner_reuses_completed_stages_but_invalidates_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            base, here, model, folders = setup(root)
            calls = []
            def fake_stage(command, cwd, log, callback, env=None):
                script = Path(command[4]).name
                calls.append(script)
                if script == 'build_fair_price_cache.py':
                    out = Path(command[command.index('--output')+1]); out.write_text('prices')
                    out.with_suffix('.report.json').write_text('{}')
                elif script == 'snapshot_worker.py':
                    out = Path(command[command.index('--output')+1]); out.write_text('predictions')
                    out.with_suffix('.audit.json').write_text('{}')
                elif script == 'strict_summary.py':
                    out = Path(command[command.index('--folder')+1]); (out/'strict_report.json').write_text('{}')
            argv = ['strict_run.py','--source-dir',str(folders[0]),'--data-dir',str(folders[1])]
            with patch.multiple(strict_run,ROOT=root,BASE=base,HERE=here,MODELS=[model]), patch('sys.argv',argv), patch('strict_run.run_stage',side_effect=fake_stage):
                strict_run.main()
                self.assertEqual(calls.count('snapshot_worker.py'),2)
                calls.clear()
                strict_run.main()
                self.assertEqual(calls,['quality.py','strict_summary.py'])
                manifests = [json.loads(p.read_text()) for p in (here/'artifacts').glob('strict_*/manifest.json')]
                self.assertTrue(any(sum(s.get('reused',False) for s in m['stages'].values())==3 for m in manifests))
                data = pd.read_csv(folders[1]/'a_master.csv'); data['price']=13000
                data.to_csv(folders[1]/'a_master.csv',index=False)
                calls.clear()
                strict_run.main()
                self.assertEqual(calls.count('snapshot_worker.py'),2)

    def test_preflight_failure_is_persisted_without_starting_a_child(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            base, here, model, folders = setup(root)
            (folders[1]/'arrival_evidence.jsonl').write_text('{"broken": "')
            argv = ['strict_run.py','--source-dir',str(folders[0]),'--data-dir',str(folders[1])]
            with patch.multiple(strict_run,ROOT=root,BASE=base,HERE=here,MODELS=[model]), patch('sys.argv',argv), patch('strict_run.run_stage') as child:
                with self.assertRaises(json.JSONDecodeError): strict_run.main()
                child.assert_not_called()
            manifests = list((here/'artifacts').glob('strict_*/manifest.json'))
            self.assertEqual(json.loads(manifests[0].read_text())['status'],'failed')

    def test_three_future_horizons_use_new_models_and_are_cache_scoped(self):
        import joblib
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            base, here, price, folders = setup(root)
            target = pd.read_csv(folders[1]/'a_master.csv')
            target['last_observed_at'] = '2026-09-18 09:00'
            target.to_csv(folders[1]/'a_master.csv', index=False)
            model_root = root/'new_models'
            for kind, filename in [('demand_state_model', 'demand_state.joblib'),
                                   ('alternative_arrival_model', 'alternative_arrival.joblib')]:
                folder = model_root/kind
                folder.mkdir(parents=True)
                payload = {key: {str(h): {} for h in [1, 3, 5, 7]}
                           for key in ['models', 'selected_features']}
                joblib.dump(payload, folder/filename)
                (folder/'training_report.json').write_text(json.dumps({'observation_cutoff': '2026-09-01'}))
            buy = model_root/'buy_timing_model'
            buy.mkdir()
            (buy/'policy.json').write_text(json.dumps({'profiles': {'balanced': {str(h): {} for h in [1, 3, 5, 7]}}}))
            worker_calls = []
            def fake_stage(command, cwd, log, callback, env=None):
                self.assertEqual(env['DECISION_ARTIFACT_ROOT'], str(model_root.resolve()))
                script = Path(command[4]).name
                if script == 'build_fair_price_cache.py':
                    out = Path(command[command.index('--output')+1])
                    out.write_text('prices')
                    out.with_suffix('.report.json').write_text('{}')
                elif script == 'snapshot_worker.py':
                    worker_calls.append(command)
                    out = Path(command[command.index('--output')+1])
                    out.write_text('predictions')
                    out.with_suffix('.audit.json').write_text('{}')
                elif script == 'strict_summary.py':
                    out = Path(command[command.index('--folder')+1])
                    (out/'strict_report.json').write_text('{}')
            argv = ['strict_run.py', '--model-root', str(model_root), '--source-dir', str(folders[0]),
                    '--data-dir', str(folders[1]), '--horizons', '1', '3', '5']
            with patch.multiple(strict_run, ROOT=root, BASE=base, HERE=here, MODELS=[price]), \
                    patch('sys.argv', argv), patch('strict_run.run_stage', side_effect=fake_stage):
                strict_run.main()
                self.assertEqual(len(worker_calls), 2)
                for command in worker_calls:
                    self.assertEqual(command[command.index('--horizons')+1:], ['1', '3', '5'])
                strict_run.main()
                self.assertEqual(len(worker_calls), 2)  # Equal scope reuses.
                argv.extend(['7'])
                strict_run.main()
                self.assertEqual(len(worker_calls), 4)  # 7-day scope cannot reuse 5-day output.
                manifests = [json.loads(p.read_text()) for p in (here/'artifacts').glob('strict_*/manifest.json')]
                five = next(m for m in manifests if m['evaluation_horizons_days'] == [1, 3, 5])
                self.assertEqual(set(five['label_readiness'][0]['horizons']), {'1', '3', '5'})
                self.assertEqual(five['model_root'], str(model_root.resolve()))


if __name__ == '__main__': unittest.main()
