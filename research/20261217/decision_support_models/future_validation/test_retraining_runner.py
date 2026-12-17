"""Runner regression tests: fake models and subprocesses, never real fitting."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import run_retraining as runner
from stage_cache import file_hash


def temporary_workspace():
    # Keep atomic-file tests in the writable project workspace, not the
    # desktop sandbox's redirected system Temp directory.
    return tempfile.TemporaryDirectory(dir=runner.ROOT / 'tmp', prefix='retraining_test_')


class RetrainingTests(unittest.TestCase):
    def test_completion_message_does_not_claim_an_old_fixed_future_date(self):
        text = runner.completion_scope_message({'outcome_cutoff_jst': '2026-11-04 09:49:51',
                                                'horizons_days': [1, 3, 5, 7]})
        self.assertIn('2026-11-04', text)
        self.assertIn('1/3/5/7', text)
        self.assertNotIn('10/14', text)
        self.assertIn('固定しません', text)

    def test_purged_training_requires_train_and_validation_outcome_windows(self):
        with self.assertRaisesRegex(ValueError, '不足する予測期間: \\[7\\]日'):
            runner.validate_minimum_span('2026-09-27 23:22:43', '2026-10-08 23:29:00')
        with self.assertRaisesRegex(ValueError, '時刻を確定'):
            runner.validate_minimum_span(pd.NaT, pd.Timestamp('2026-10-20'))
        with self.assertRaisesRegex(ValueError, '成立保証ではありません'):
            runner.validate_minimum_span('2026-09-27 23:22:43', '2026-10-11 23:22:43')
        runner.validate_minimum_span('2026-09-27 23:22:43', '2026-10-11 23:22:44')

    def test_period_failure_stops_before_preparation_inference_and_fitting(self):
        with temporary_workspace() as tmp, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-10-08'))), \
                    patch.object(runner, 'select_validation_runs') as select, \
                    patch.object(runner, 'run_stage') as stage, patch.object(runner, 'execute_training') as fit:
                with self.assertRaisesRegex(ValueError, '時系列検証に必要な期間'):
                    runner.main(['--prepare', '--data-dir', tmp, '--cutoff-date', '2026-10-08'])
                select.assert_not_called()
                stage.assert_not_called()
                fit.assert_not_called()

    def test_results_are_scoped_to_the_fixed_snapshot_not_global_latest(self):
        with temporary_workspace() as tmp, patch.object(runner, 'ARTIFACTS', Path(tmp)):
            root = Path(tmp)
            target = root / 'data_10_8'
            wrong = root / 'different_run'
            wrong.mkdir()
            (root / 'retraining_latest.json').write_text(json.dumps({'folder': str(wrong)}))
            with self.assertRaisesRegex(ValueError, '実行履歴はまだありません'):
                runner.show_results(target)
            runner.target_pointer(target).write_text(json.dumps({'folder': str(wrong)}))
            (wrong / 'training_state.json').write_text(json.dumps({'status': 'completed',
                'context': {'training_target': str((root / 'data_10_9').resolve())}}))
            with self.assertRaisesRegex(ValueError, '締切版の結果ではありません'):
                runner.show_results(target)

    def test_missing_evidence_stops_before_preparation_or_fit(self):
        with temporary_workspace() as tmp:
            folder = Path(tmp)
            (folder / 'a_master.csv').write_text('ticket_id\nx\n')
            with patch.object(runner, 'execute_training') as fit, patch.object(runner, 'run_stage') as stage:
                with self.assertRaisesRegex(ValueError, 'snapshot_evidence.json'):
                    runner.main(['--prepare', '--data-dir', str(folder)])
                fit.assert_not_called()
                stage.assert_not_called()

    def test_planned_buy_oof_requires_five_shared_times_each_horizon(self):
        keys = [['t', f'2026-10-{i:02d} 10:00:00'] for i in range(1, 6)]
        reports = {kind: {'planned_oof_keys': {h: keys for h in map(str, runner.HORIZONS_DAYS)}}
                   for kind in ('demand', 'alternative')}
        self.assertTrue(runner.buy_readiness(reports)['ok'])
        reports['alternative']['planned_oof_keys']['7'] = keys[:4]
        self.assertFalse(runner.buy_readiness(reports)['ok'])
        reports['alternative']['planned_oof_keys']['7'] = [['other', k[1]] for k in keys]
        self.assertEqual(runner.buy_readiness(reports)['horizons']['7']['planned_aligned_rows'], 0)

    def test_missing_five_day_oof_cannot_be_silently_skipped(self):
        keys = [['t', f'2026-10-{i:02d}'] for i in range(1, 6)]
        reports = {k: {'planned_oof_keys': {str(h): keys for h in runner.HORIZONS_DAYS}}
                   for k in runner.MODELS}
        reports['alternative']['planned_oof_keys'].pop('5')
        self.assertFalse(runner.buy_readiness(reports)['ok'])
        self.assertEqual(runner.buy_readiness(reports)['horizons']['5']['planned_aligned_rows'], 0)

    def test_cutoff_rejects_future_outcomes_not_just_future_filenames(self):
        runner.validate_cutoff(pd.Timestamp('2026-10-08 23:59:59'), '2026-10-08')
        with self.assertRaisesRegex(ValueError, 'より後'):
            runner.validate_cutoff(pd.Timestamp('2026-10-09'), '2026-10-08')
        with self.assertRaisesRegex(ValueError, 'YYYY-MM-DD'):
            runner.validate_cutoff(pd.Timestamp('2026-10-08'), 'bad')

    def test_cutoff_violation_stops_before_preparation_and_fit(self):
        with temporary_workspace() as tmp, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-10-09'))), \
                    patch.object(runner, 'select_validation_runs') as select, \
                    patch.object(runner, 'run_stage') as stage, patch.object(runner, 'execute_training') as fit:
                with self.assertRaisesRegex(ValueError, 'より後'):
                    runner.main(['--prepare', '--data-dir', tmp, '--cutoff-date', '2026-10-08'])
                select.assert_not_called()
                stage.assert_not_called()
                fit.assert_not_called()

    def test_oct08_launches_are_frozen_and_never_use_latest(self):
        launch = json.loads((runner.ROOT / '.vscode/launch.json').read_text(encoding='utf-8'))
        configs = [c for c in launch['configurations'] if c['name'].startswith('[27 1・3・5・7日]')
                   and c['program'].endswith('run_retraining.py')]
        self.assertEqual(len(configs), 4)
        for c in configs:
            self.assertIn('${workspaceFolder}/tiketen_date_data/data_10_8', c['args'])
            self.assertEqual(c['args'][c['args'].index('--cutoff-date') + 1], '2026-10-08')
        self.assertIn('--check', configs[0]['args'])
        self.assertIn('--prepare', configs[1]['args'])
        self.assertIn('--results', configs[3]['args'])

    def test_prepared_folder_must_match_exact_runs_not_stale_latest(self):
        with temporary_workspace() as tmp:
            root = Path(tmp)
            folder = root / 'prepared'
            folder.mkdir()
            (folder / 'manifest.json').write_text(json.dumps({'status': 'completed', 'horizons_days': list(runner.HORIZONS_DAYS),
                                                             'validation_runs': [str(root / 'old')]}))
            (root / 'observed_training_latest.json').write_text(json.dumps({'folder': str(folder)}))
            with patch.object(runner, 'ARTIFACTS', root):
                self.assertIsNone(runner.find_prepared([root / 'new']))
                self.assertEqual(runner.find_prepared([root / 'old']), folder)
                (folder / 'manifest.json').write_text(json.dumps({'status': 'completed',
                    'horizons_days': [1, 3, 7], 'validation_runs': [str(root / 'old')]}))
                self.assertIsNone(runner.find_prepared([root / 'old']))

    def test_latest_run_required_and_same_source_uses_newest_outcome(self):
        with temporary_workspace() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            (source / 'a_master.csv').write_text('s')
            ends, paths, hashes = {}, [], []
            for i in (1, 2):
                target = root / f'target{i}'
                target.mkdir()
                (target / 'a_master.csv').write_text(str(i))
                run = root / f'strict_{i}'
                run.mkdir()
                guards = {str(p): file_hash(p) for folder in (source, target) for p in folder.glob('*_master.csv')}
                (run / 'manifest.json').write_text(json.dumps({'status': 'completed',
                    'evaluation_version': 'snapshot_evidence_v4', 'snapshot_hashes': guards,
                    'label_readiness': [{'source': str(source), 'target': str(target),
                                         'prediction_time_jst': '2026-09-28 10:00:00'}]}))
                ends[target] = pd.Timestamp(f'2026-10-0{i} 10:00:00')
                paths.append(run)
                hashes.append(runner.csv_hashes(target))
            with patch.object(runner, 'ARTIFACTS', root), patch.object(runner, 'check_target'), \
                    patch('observation.read_snapshot', side_effect=lambda p: p), \
                    patch('observation.snapshot_end', side_effect=lambda p: ends[p]):
                selected = runner.select_validation_runs(hashes[1], ends[root / 'target2'], runner.START_AT)
                self.assertEqual(selected, [paths[1]])
                with self.assertRaisesRegex(ValueError, '最新CSV'):
                    runner.select_validation_runs({'a_master.csv': 'other'}, ends[root / 'target2'], runner.START_AT)
                with self.assertRaisesRegex(ValueError, '開始日'):
                    runner.select_validation_runs(hashes[1], ends[root / 'target2'], '2026-10-01', [paths[1]])

    def test_isolated_stages_resume_and_changed_output_is_recomputed(self):
        with temporary_workspace() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            folder = root / 'run'
            folder.mkdir()
            production = root / 'production.model'
            production.write_text('old model')
            source = root / 'frame'
            source.write_text('verified frame')
            calls = []
            output = folder / 'models/demand_state_model/demand_state.joblib'
            def fake_stage(command, cwd, log, callback=None, **kwargs):
                self.assertEqual(Path(kwargs['env']['DECISION_ARTIFACT_ROOT']), folder / 'models')
                calls.append(command)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text('new model')
            specs = ([os.sys.executable], [('demand', root / 'train.py', ['--observed-frame', 'demand_observed.joblib'], [output])])
            with patch.object(runner, 'ARTIFACTS', root), patch.object(runner, 'train_stages', return_value=specs), \
                    patch.object(runner, 'run_stage', side_effect=fake_stage):
                runner.execute_training(root, folder, {str(source): file_hash(source)})
                self.assertEqual(len(calls), 1)
                self.assertEqual(production.read_text(), 'old model')
                self.assertFalse(runner.read_json(folder / 'training_state.json')['production_updated'])
                runner.execute_training(root, folder, {str(source): file_hash(source)})
                self.assertEqual(len(calls), 1)
                output.write_text('tampered')
                runner.execute_training(root, folder, {str(source): file_hash(source)})
                self.assertEqual(len(calls), 2)

    def test_stage_failure_does_not_mark_completion(self):
        with temporary_workspace() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            specs = ([], [('demand', folder / 'train.py', [], [folder / 'missing'])])
            with patch.object(runner, 'ARTIFACTS', folder), patch.object(runner, 'train_stages', return_value=specs), \
                    patch.object(runner, 'run_stage', side_effect=RuntimeError('test failure')):
                with self.assertRaisesRegex(RuntimeError, 'test failure'):
                    runner.execute_training(folder, folder, {})
                self.assertEqual(runner.read_json(folder / 'training_state.json')['status'], 'failed')

    def test_environment_redirects_all_three_model_outputs(self):
        with temporary_workspace() as tmp:
            env = dict(os.environ, DECISION_ARTIFACT_ROOT=tmp)
            for directory in [*runner.MODELS.values(), 'buy_timing_model']:
                command = [os.sys.executable, '-X', 'utf8', '-c',
                           'import config; print(config.ARTIFACT_DIR)']
                result = runner.subprocess.run(command, cwd=runner.BASE / directory, env=env,
                                               capture_output=True, text=True, check=True)
                self.assertEqual(Path(result.stdout.strip()), Path(tmp) / directory)

    def test_all_model_configs_agree_on_four_forecast_horizons(self):
        for directory in [*runner.MODELS.values(), 'buy_timing_model']:
            result = runner.subprocess.run(
                [os.sys.executable, '-c', 'import config,json;print(json.dumps(config.HORIZONS_DAYS))'],
                cwd=runner.BASE / directory, capture_output=True, text=True, check=True)
            self.assertEqual(tuple(json.loads(result.stdout)), runner.HORIZONS_DAYS)

    def test_buy_inputs_use_new_run_oof_not_production_oof(self):
        with temporary_workspace() as tmp:
            root = Path(tmp)
            for kind, directory in runner.MODELS.items():
                source = root / directory / 'oof_predictions.csv'
                source.parent.mkdir()
                source.write_text('new-' + kind)
            result = runner.subprocess.run(
                [os.sys.executable, '-X', 'utf8', 'prepare_inputs.py'],
                cwd=runner.BASE / 'buy_timing_model',
                env=dict(os.environ, DECISION_ARTIFACT_ROOT=str(root)),
                capture_output=True, text=True, check=True)
            self.assertIn('copied', result.stdout)
            self.assertEqual((root / 'buy_timing_model/inputs/demand_oof.csv').read_text(), 'new-demand')
            self.assertEqual((root / 'buy_timing_model/inputs/alternative_oof.csv').read_text(), 'new-alternative')

    def test_stages_use_observed_frame_and_preserve_order(self):
        _, specs = runner.train_stages(Path('isolated'))
        self.assertEqual([item[0] for item in specs],
                         ['demand', 'demand_evaluate', 'alternative', 'alternative_evaluate',
                          'buy_inputs', 'buy', 'buy_evaluate'])
        self.assertEqual(specs[0][2], ['--observed-frame', 'demand_observed.joblib'])
        self.assertEqual(specs[2][2], ['--observed-frame', 'alternative_observed.joblib'])
        self.assertTrue(all(item[1].name != 'run_training.py' for item in specs))

    def test_oof_change_invalidates_downstream_signature(self):
        with temporary_workspace() as tmp:
            root = Path(tmp)
            for directory in runner.MODELS.values():
                path = root / directory / 'oof_predictions.csv'
                path.parent.mkdir()
                path.write_text('first')
            before = runner.stage_dependencies('buy_inputs', root)
            (root / 'demand_state_model/oof_predictions.csv').write_text('changed')
            self.assertNotEqual(before, runner.stage_dependencies('buy_inputs', root))

    def test_check_with_ready_frames_never_calls_fitting(self):
        with temporary_workspace() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            prepared = root / 'prepared'
            prepared.mkdir()
            for kind in runner.MODELS:
                frame = prepared / f'{kind}_observed.joblib'
                frame.write_text('verified test input')
                frame.with_suffix('.manifest.json').write_text(json.dumps({
                    'input_hashes': {}, 'frame_sha256': file_hash(frame)}))
            keys = [['t', f'2026-10-{i:02d} 10:00:00'] for i in range(1, 6)]
            def fake_audit(command, cwd, log, **kwargs):
                self.assertIn('--audit-kind', command)
                output = Path(command[command.index('--audit-output') + 1])
                output.write_text(json.dumps({'ok': True,
                    'horizons': {h: {'ok': True, 'rows': 100, 'independent_prediction_days': 6}
                                 for h in map(str, runner.HORIZONS_DAYS)},
                    'planned_oof_keys': {h: keys for h in map(str, runner.HORIZONS_DAYS)}}))
            with patch.object(runner, 'ARTIFACTS', root), \
                    patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-10-20'))), \
                    patch.object(runner, 'select_validation_runs', return_value=[root / 'v4']), \
                    patch.object(runner, 'find_prepared', return_value=prepared), \
                    patch.object(runner, 'run_stage', side_effect=fake_audit), \
                    patch.object(runner, 'execute_training') as fit:
                self.assertEqual(runner.main(['--check', '--data-dir', str(root)]), 0)
                fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
