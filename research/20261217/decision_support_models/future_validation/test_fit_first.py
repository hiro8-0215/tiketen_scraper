"""Fitting-path regressions use fake estimators, never GPU/real learning."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import joblib
from fit_first_common import HORIZONS, group_fold, group_splits, cohort_audit, aligned_audit
import fit_first_worker as worker
import run_retraining as runner
import fit_first_runner as fit_runner
import snapshot_worker
import fit_first_prepare
import audit_fit_labels


class FakeModel:
    def fit(self, x, y):
        self.seen = set(x.feature)
        return self


def synthetic_frame(kind):
    rows = []
    for i in range(160):
        for moment in pd.to_datetime(['2026-09-27', '2026-10-01']):
            row = {'ticket_id': str(i), 'duplicate_group': 'g' + str(i),
                   'landmark_at': moment, 'feature': i, 'semantic_feature': 'seat',
                   'event_id': 'event', 'price': 5000.0, 'fair_price': 6000.0}
            for h in HORIZONS:
                row[f'{"state" if kind == "demand" else "alternative"}_{h}d'] = i % (3 if kind == 'demand' else 2)
                if kind == 'alternative':
                    row[f'potential_savings_{h}d'] = 100.0
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.attrs['snapshot_dir'] = 'fake-source'
    return frame


class FitFirstTests(unittest.TestCase):
    def test_label_diagnostic_selects_only_exact_completed_target(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT / 'tmp') as tmp:
            root = Path(tmp)
            target = root / 'data_10_8'
            for name, data, status in [('001',target,'completed'), ('002',root/'data_10_9','completed'),
                                       ('003',target,'failed')]:
                folder = root / ('fit_first_inputs_' + name)
                folder.mkdir()
                (folder / 'manifest.json').write_text(json.dumps({'target':str(data), 'status':status}))
            self.assertEqual(audit_fit_labels.select_prepared(target,root).name, 'fit_first_inputs_001')
            with self.assertRaisesRegex(ValueError, '完了済み入力準備'):
                audit_fit_labels.select_prepared(root/'data_10_14',root)

    def test_label_preparation_never_loads_frozen_decision_weights(self):
        args = SimpleNamespace(labels_only=True, export_frame=Path('output.joblib'), kind='demand')
        with patch.object(snapshot_worker.joblib, 'load') as load:
            self.assertEqual(snapshot_worker.prediction_scope(args, pd.Timestamp('2026-09-27')), (None, ()))
            load.assert_not_called()
        args.export_frame = None
        with self.assertRaisesRegex(ValueError, '--export-frame'):
            snapshot_worker.prediction_scope(args, pd.Timestamp('2026-09-27'))

    def test_two_real_times_allow_group_crossfit_for_all_horizons(self):
        for kind in ('demand', 'alternative'):
            report = cohort_audit(synthetic_frame(kind), kind)
            self.assertTrue(report['ok'])
            self.assertEqual(set(report['horizons']), {'1', '3', '5', '7'})
            self.assertEqual(report['horizons']['7']['source_times'], 2)
            self.assertEqual(report['future_evaluation_status'], 'pending')

    def test_groups_never_cross_training_and_prediction_sets(self):
        frame = synthetic_frame('demand')
        found = []
        for fold, ti, vi in group_splits(frame, 'state_7d', (0, 1, 2)):
            self.assertFalse(set(frame.iloc[ti].duplicate_group) & set(frame.iloc[vi].duplicate_group))
            self.assertTrue(all(group_fold(g) == fold for g in frame.iloc[vi].duplicate_group))
            found.extend(vi)
        self.assertEqual(sorted(found), list(range(len(frame))))

    def test_unknown_labels_never_become_negative_training_rows(self):
        frame = synthetic_frame('alternative')
        frame.loc[:20, 'alternative_7d'] = -1
        report = cohort_audit(frame, 'alternative')
        self.assertEqual(report['horizons']['7']['rows'], len(frame) - 21)
        frame.alternative_7d = 1
        self.assertFalse(cohort_audit(frame, 'alternative')['ok'])

    def test_policy_requires_shared_rows_but_not_five_source_times(self):
        reports = {k: cohort_audit(synthetic_frame(k), k) for k in ('demand', 'alternative')}
        self.assertTrue(aligned_audit(reports)['ok'])
        reports['alternative']['horizons']['5']['planned_keys'] = []
        self.assertFalse(aligned_audit(reports)['ok'])

    def test_class_failure_keeps_real_counts_and_buy_alignment(self):
        alternative = synthetic_frame('alternative')
        alternative.alternative_7d = 1
        reports = {'demand': cohort_audit(synthetic_frame('demand'), 'demand'),
                   'alternative': cohort_audit(alternative, 'alternative')}
        failed = reports['alternative']['horizons']['7']
        self.assertFalse(failed['ok'])
        self.assertEqual(failed['classes'], {'1': len(alternative)})
        self.assertEqual(failed['rows'], len(alternative))
        self.assertEqual(aligned_audit(reports)['rows']['7'], len(alternative))

    def test_explicit_fit_first_bypasses_only_internal_temporal_period_gate(self):
        with patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-10-08'))), \
                patch.object(fit_runner, 'run_fit_first', return_value=0) as new, \
                patch.object(runner, 'validate_minimum_span') as old, contextlib.redirect_stdout(io.StringIO()):
            runner.main(['--fit-first', '--check', '--data-dir', 'fake', '--cutoff-date', '2026-10-08'])
            new.assert_called_once()
            old.assert_not_called()
        with patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-10-09'))), \
                patch.object(fit_runner, 'run_fit_first') as new, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'より後'):
                runner.main(['--fit-first', '--prepare', '--data-dir', 'fake', '--cutoff-date', '2026-10-08'])
            new.assert_not_called()

    def test_check_does_not_prepare_generate_or_fit(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT / 'tmp') as tmp:
            root = Path(tmp)
            fake_args = SimpleNamespace(start_at='2026-09-27', cutoff_date='2026-10-08', check=True, prepare=False)
            with patch.object(runner, 'ARTIFACTS', root), \
                    patch.object(fit_runner, 'discover_sources', return_value=([(root, pd.Timestamp('2026-09-27'))], [])), \
                    patch.object(fit_runner, 'snapshot_guards', return_value={}), \
                    patch.object(fit_runner, 'file_hash', return_value='x'), \
                    patch('fit_first_prepare.prepare') as prepare, \
                    patch.object(runner, 'execute_training') as fit, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(fit_runner.run_fit_first(fake_args, root, {}, pd.Timestamp('2026-10-08')), 0)
                prepare.assert_not_called()
                fit.assert_not_called()

    def test_prepare_only_requires_fit_first_and_never_enters_old_training(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.main(['--prepare-only'])
        with patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-10-15'))), \
                patch.object(fit_runner, 'run_fit_first', return_value=0) as entry, \
                patch.object(runner, 'execute_training') as fit, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(['--fit-first', '--prepare-only', '--data-dir', 'fake']), 0)
            args = entry.call_args.args[0]
            self.assertTrue(args.prepare_only)
            self.assertTrue(args.prepare)
            self.assertFalse(args.check)
            fit.assert_not_called()

    def test_prepare_only_completed_audit_never_fits(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT / 'tmp') as tmp:
            root = Path(tmp)
            prepared = root / 'prepared'
            def read(path):
                if path.name.startswith('fit_first_prepared_'):
                    return {'folder': str(prepared)}
                if path.name == 'manifest.json':
                    return {'status': 'completed'}
                if path.name.endswith('_observed.manifest.json'):
                    return {'input_hashes': {}, 'frame_sha256': 'x'}
                kind = 'demand' if path.name.startswith('demand') else 'alternative'
                return cohort_audit(synthetic_frame(kind), kind)
            (root / 'fit_first_prepared_test.json').write_text('{}')
            args = SimpleNamespace(start_at='2026-09-27', cutoff_date='2026-10-15',
                                   check=False, prepare=True, prepare_only=True)
            with patch.object(runner, 'ARTIFACTS', root), \
                    patch.object(runner, 'read_json', side_effect=read), \
                    patch.object(fit_runner, 'discover_sources', return_value=([(root, pd.Timestamp('2026-09-27'))], [])), \
                    patch.object(fit_runner, 'snapshot_guards', return_value={}), \
                    patch.object(fit_runner, 'file_hash', return_value='x'), \
                    patch.object(fit_runner, 'fingerprint', return_value='test'), \
                    patch.object(fit_runner.metadata, 'version', return_value='test'), \
                    patch.object(fit_runner, 'run_stage'), \
                    patch.object(runner, 'execute_training') as fit, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(fit_runner.run_fit_first(args, root, {}, pd.Timestamp('2026-10-15')), 0)
                fit.assert_not_called()

    def test_four_independent_final_models_and_crossfit_policy_inputs(self):
        for kind in ('demand', 'alternative'):
            with tempfile.TemporaryDirectory(dir=runner.ROOT / 'tmp') as tmp:
                root = Path(tmp)
                fits = []
                def fit(model, x, y, label):
                    fits.append((label, len(x)))
                    model.fit(x, y)
                def predict(model, x):
                    self.assertFalse(model.seen & set(x.feature))
                    return (np.tile([.5, .3, .2], (len(x), 1)) if kind == 'demand'
                            else np.full(len(x), .3))
                config = SimpleNamespace(ARTIFACT_DIR=root, PIPELINE_VERSION='fake')
                features = SimpleNamespace(feature_profiles=lambda f: {'semantic': (['feature'], ['semantic_feature'])})
                modeling = SimpleNamespace(make_pipeline=lambda *a, **k: FakeModel(),
                    enforce_monotonic_horizons=lambda f: f, aligned_probabilities=predict,
                    predict_positive_probability=predict, probability_metrics=lambda y, p: {'rows': len(y)},
                    metrics=lambda y, p: {'rows': len(y)})
                with patch.dict(sys.modules, {'config': config, 'features': features, 'modeling': modeling,
                                             'train': SimpleNamespace(_fit_with_heartbeat=fit)}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    report = worker.fit_predictions(synthetic_frame(kind), kind, pd.Timestamp('2026-10-08'), 'fingerprint')
                self.assertEqual(len(fits), 20)  # 4 folds plus full fit, all 4 horizons.
                self.assertEqual(sum('full fit' in label for label, n in fits), 4)
                oof = pd.read_csv(root / 'oof_predictions.csv')
                self.assertEqual(set(oof.horizon_days), set(HORIZONS))
                self.assertTrue(oof.prediction_basis.eq('group_crossfit').all())
                self.assertEqual(report['future_evaluation_status'], 'pending')
                payload = joblib.load(root / ('demand_state.joblib' if kind == 'demand' else 'alternative_arrival.joblib'))
                self.assertEqual(set(payload['models']), {'1', '3', '5', '7'})
                self.assertEqual(payload['selected_features']['5']['categorical'], ['semantic_feature'])

    def test_worker_never_defaults_to_production_output(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'isolated'):
                worker.require_isolated_root()

    def test_launches_enable_fit_first_and_keep_future_validation_subset(self):
        launch = json.loads((runner.ROOT / '.vscode/launch.json').read_text(encoding='utf-8'))
        configs = launch['configurations']
        for config in [c for c in configs if c['name'].startswith('[27 ') and c['program'].endswith('run_retraining.py')]:
            self.assertIn('--fit-first', config['args'])
        diagnostic = next(c for c in configs if '[4 ラベル診断]' in c['name'])
        self.assertTrue(diagnostic['program'].endswith('audit_fit_labels.py'))
        self.assertNotIn('--prepare', diagnostic['args'])
        for config in [c for c in configs if c['name'].startswith('[28 ') and '--horizons' in c.get('args', [])]:
            args = config['args']; index = args.index('--horizons')
            self.assertEqual(args[index+1:index+4], ['1', '3', '5'])

    def test_oct15_launches_use_verified_copy_and_prepare_only_is_distinct(self):
        launch = json.loads((runner.ROOT / '.vscode/launch.json').read_text(encoding='utf-8'))
        selected = [c for c in launch['configurations'] if c['name'].startswith('[29 ')]
        self.assertEqual(len(selected), 7)
        for config in selected:
            self.assertIn('${workspaceFolder}/decision_support_models/future_validation/inputs/data_10_15_verified', config['args'])
        prepare = next(c for c in selected if '[1 準備のみ]' in c['name'])
        self.assertIn('--prepare-only', prepare['args'])
        self.assertNotIn('--prepare', prepare['args'])
        train = next(c for c in selected if '[2 全学習]' in c['name'])
        self.assertIn('--prepare', train['args'])
        self.assertNotIn('--prepare-only', train['args'])

    def test_fitting_stages_have_required_future_evaluation_outputs(self):
        _, stages = fit_runner.fit_stages(Path('isolated-models'))
        self.assertEqual([s[0] for s in stages], ['demand', 'alternative', 'buy_inputs', 'buy'])
        for name, _, _, outputs in stages:
            if name in ('demand', 'alternative', 'buy'):
                self.assertIn('evaluation.json', [p.name for p in outputs])
        self.assertTrue(all('--observed-frame' not in s[2] for s in stages))

    def test_direct_preparation_builds_verified_frames_without_a_validation_run(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT / 'tmp') as tmp:
            root = Path(tmp)
            base, here = root / 'decision', root / 'decision/future'
            here.mkdir(parents=True)
            for relative in ['hybrid_AI_model16/artifacts/model16.joblib',
                             'semantic_feature_data/semantic_features.csv',
                             'semantic_feature_data/semantic_manifest.json', '手動_data/master_a.csv']:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'fake-frozen-context')
            source, target = root / 'source', root / 'target'
            for folder in [source, target]:
                folder.mkdir()
                (folder / 'a_master.csv').write_text('unchanged original')
            original = (source / 'a_master.csv').read_bytes()
            def normalized(folder, destination):
                destination.mkdir(parents=True)
                (destination / 'a_master.csv').write_text('fake normalized copy')
                return destination
            stages = []
            def stage(command, cwd, log):
                stages.append(command)
                if '--output' in command and '--labels-only' not in command:
                    Path(command[command.index('--output')+1]).write_text('fake price data')
                if '--labels-only' in command:
                    kind = command[command.index('--kind')+1]
                    joblib.dump(synthetic_frame(kind), Path(command[command.index('--export-frame')+1]))
            identities = {'event|ticket:' + str(i): 'physical-' + str(i) for i in range(160)}
            with patch.object(fit_first_prepare, 'HERE', here), patch.object(fit_first_prepare, 'BASE', base), \
                    patch.object(fit_first_prepare, 'ROOT', root), \
                    patch.object(fit_first_prepare, 'run_stage', side_effect=stage), \
                    patch.object(fit_first_prepare, 'prepare_snapshot', side_effect=normalized), \
                    patch.object(fit_first_prepare, 'pair_identities', return_value=identities):
                output = fit_first_prepare.prepare([source], target, pd.Timestamp('2026-10-08'), 'context')
            state = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(state['status'], 'completed')
            self.assertFalse(state['training_executed'])
            self.assertEqual((source / 'a_master.csv').read_bytes(), original)
            self.assertEqual(sum('--labels-only' in c for c in stages), 2)
            self.assertFalse(any('--validation-run' in c for c in stages))
            for kind in ('demand', 'alternative'):
                path = output / f'{kind}_observed.joblib'
                frame = joblib.load(path)
                self.assertEqual(frame.attrs['schema'], 'observed_cohort_v1')
                self.assertTrue(frame.attrs['no_daily_backfill'])
                self.assertEqual(set(cohort_audit(frame, kind)['horizons']), {'1', '3', '5', '7'})
                meta = json.loads(path.with_suffix('.manifest.json').read_text())
                self.assertTrue(meta['input_hashes'])
                self.assertTrue(all(Path(p).is_relative_to(output) for p in meta['input_hashes']))

    def test_policy_fit_uses_group_crossfit_rows_and_all_four_periods(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT / 'tmp') as tmp:
            root = Path(tmp)
            demand, alternative = root / 'd.csv', root / 'a.csv'
            for path in [demand, alternative]:
                pd.DataFrame({'prediction_basis': ['group_crossfit']}).to_csv(path, index=False)
            frame = pd.DataFrame({'horizon_days': [1, 3, 5, 7], 'potential_savings': [0., 10., 20., 30.]})
            modules = {'config': SimpleNamespace(ARTIFACT_DIR=root, DEMAND_OOF=demand,
                                                 ALTERNATIVE_OOF=alternative, PIPELINE_VERSION='fake',
                                                 PROFILES={'balanced': {}}),
                       'data_loader': SimpleNamespace(load_oof=lambda *a: frame),
                       'train_policy': SimpleNamespace(_candidates=lambda: iter([{'coefficient': 1}]),
                                                        _mean_regret=lambda *a: 1.0),
                       'decision': SimpleNamespace(apply_policy=lambda f, p: f,
                                                   summarize=lambda f, p: {'rows': len(f)})}
            with patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
                report = worker.fit_policy()
                self.assertEqual(set(report['profiles']['balanced']), {'1', '3', '5', '7'})
                self.assertEqual(report['future_evaluation_status'], 'pending')
                pd.DataFrame({'prediction_basis': ['in_sample']}).to_csv(demand, index=False)
                with self.assertRaisesRegex(ValueError, 'group-crossfit'):
                    worker.fit_policy()


if __name__ == '__main__':
    unittest.main()
