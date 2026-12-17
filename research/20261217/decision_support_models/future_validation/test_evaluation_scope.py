"""Future horizons and isolated model selection; no real model fitting."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
import evaluation_scope as scope
import run_retraining as runner
from stage_cache import file_hash


class EvaluationScopeTests(unittest.TestCase):
    def test_exact_cutoff_requires_explicit_boundary_and_later_information_is_rejected(self):
        time = '2026-11-04 09:49:51'
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            scope.validate_prediction_time(time, time)
        scope.validate_prediction_time(time, time, True)
        scope.validate_prediction_time(time, '2026-11-04 09:49:52')
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            scope.validate_prediction_time(time, '2026-11-04 09:49:50', True)
        with self.assertRaises(ValueError):
            scope.validate_prediction_time('NaT', time, True)

    def test_boundary_model_bundle_must_match_exact_snapshot_evidence(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            folder = Path(tmp); source = folder/'source'; source.mkdir()
            csv = source/'a_master.csv'; csv.write_bytes(b'ticket_id\nx\n')
            root = folder/'fit/models'; root.mkdir(parents=True)
            observed = folder/'prepared'; observed.mkdir()
            (root.parent/'training_state.json').write_text(json.dumps({'observed_dir': str(observed),
                'context': {'training_method': 'group_crossfit_then_full_fit'}}))
            (observed/'manifest.json').write_text(json.dumps({'status': 'completed', 'input_hashes': {str(csv.resolve()): file_hash(csv)}}))
            with patch.object(scope, 'completed_model_root', return_value=root.resolve()):
                self.assertTrue(scope.verify_cutoff_origin(root, source))
                csv.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    scope.verify_cutoff_origin(root, source)
            with patch.object(scope, 'completed_model_root', return_value=folder/'other'):
                with self.assertRaisesRegex(ValueError, 'exact completed'):
                    scope.verify_cutoff_origin(root, source)

    def test_evaluate_five_does_not_remove_seven_day_training_weights(self):
        payload = {key: {str(h): object() for h in (1, 3, 5, 7)}
                   for key in ('selected_features', 'models', 'temperatures')}
        self.assertEqual(scope.prediction_horizons(payload, [1, 3, 5]), (1, 3, 5))
        self.assertEqual(set(payload['models']), {'1', '3', '5', '7'})
        self.assertEqual(scope.prediction_horizons(payload), (1, 3, 5, 7))

    def test_missing_five_weights_and_policy_cannot_fall_back(self):
        with self.assertRaisesRegex(ValueError, '学習済み重みがありません'):
            scope.prediction_horizons({'selected_features': {'1': {}, '3': {}, '7': {}}}, [1, 3, 5])
        with self.assertRaisesRegex(ValueError, 'models'):
            scope.prediction_horizons({'selected_features': {'5': {}}, 'models': {}}, [5])
        with self.assertRaisesRegex(ValueError, '係数がありません'):
            scope.validate_policy_horizons({'profiles': {'balanced': {'1': {}, '3': {}, '7': {}}}}, [1, 3, 5])

    def test_bad_horizons_rejected(self):
        for horizons in ([], [1, 1], [1, 2], [0]):
            with self.assertRaises(ValueError):
                scope.normalize_horizons(horizons)

    def test_oct14_requires_five_not_seven_days_and_checks_hours(self):
        scope.validate_future_window('2026-10-09 23:00:00', '2026-10-14 23:00:00', (1, 3, 5))
        with self.assertRaisesRegex(ValueError, '満了していません'):
            scope.validate_future_window('2026-10-09 23:00:00', '2026-10-14 22:59:59', (1, 3, 5))
        with self.assertRaises(ValueError):
            scope.validate_future_window('2026-10-09 23:00:00', '2026-10-14 23:00:00', (1, 3, 5, 7))

    def test_completed_exact_training_models_required_not_global_latest(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            root = Path(tmp)
            target = root/'data_10_8'
            folder = root/'refit'
            folder.mkdir()
            with patch.object(runner, 'ARTIFACTS', root):
                with self.assertRaisesRegex(ValueError, 'まだ学習されていません'):
                    scope.completed_model_root(target)
                runner.target_pointer(target).write_text(json.dumps({'folder': str(folder)}))
                state_file = folder/'training_state.json'
                state = {'status': 'running', 'context': {'training_target': str(target.resolve())}}
                state_file.write_text(json.dumps(state))
                with self.assertRaisesRegex(ValueError, '未完了'):
                    scope.completed_model_root(target)
                output = folder/'fake_weights'
                output.write_text('not a real model')
                state.update(status='completed', stages={kind: {'status': 'completed', 'outputs': {str(output): file_hash(output)}}
                                                        for kind in ('demand', 'alternative', 'buy')})
                state_file.write_text(json.dumps(state))
                self.assertEqual(scope.completed_model_root(target), (folder/'models').resolve())
                output.write_text('changed')
                with self.assertRaisesRegex(ValueError, '変更・欠落'):
                    scope.completed_model_root(target)

    def test_oct14_launches_use_isolated_models_and_three_evaluation_horizons(self):
        launch = json.loads((runner.ROOT/'.vscode/launch.json').read_text(encoding='utf-8'))
        configs = [c for c in launch['configurations'] if c['name'].startswith('[28 10月14日検証]')]
        self.assertEqual(len(configs), 2)
        for item in configs:
            args = item['args']
            self.assertEqual(args[args.index('--horizons')+1:], ['1', '3', '5'])
            self.assertIn('--retraining-target', args)
            self.assertIn('${workspaceFolder}/tiketen_date_data/data_10_14', args)


if __name__ == '__main__':
    unittest.main()
