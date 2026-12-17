"""Replay a completed legacy evaluation without retraining or replacing it.

This is a post-hoc bug-fix diagnostic, NEVER a new independent future test.
Reuses saved normalized inputs, frozen manuals and Model16 prices. Re-infers
demand/alternative, proves legacy reconstruction and unchanged alternatives
match saved predictions, then evaluates the new projection and buy policy.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from run import HERE, ROOT, BASE, sha
from progress import Progress, atomic_json
from stage_process import run_stage
from strict_summary import score
sys.path.insert(0, str(ROOT))
from decision_support_models.demand_state_model.probability_paths import PROJECTION_VERSION


KEYS = ['ticket_id', 'landmark_at', 'horizon_days']
PROBABILITIES = ['p_active', 'p_sold', 'p_deleted']
POINTER = HERE/'artifacts/diagnostic_latest.json'


def verify_hashes(guards):
    for name, expected in guards.items():
        path = Path(name)
        if not path.is_file() or sha(path) != expected:
            raise ValueError('Frozen diagnostic dependency changed: ' + str(path))


def baseline_inputs(folder):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'completed' or len(manifest.get('pairs', [])) != 1:
        raise ValueError('Use a completed single-pair legacy validation')
    if manifest.get('probability_projection_version'):
        raise ValueError('This replay compares only the legacy independent-cummax projection')
    guards = {}
    for field in ['model_hashes', 'manual_hashes', 'snapshot_hashes']:
        if not manifest.get(field):
            raise ValueError('Missing baseline integrity guards: ' + field)
        guards.update(manifest[field])
    verify_hashes(guards)
    pair = Path(manifest['pairs'][0])
    required = [folder/'strict_report.json', pair/'fair_prices.csv', pair/'demand_all.csv',
                pair/'alternative_all.csv', pair/'alternative_all.audit.json']
    required += list((folder/'manual_masters').glob('master_*.csv'))
    for i in range(2):
        source = folder/'inputs'/str(i)
        if not source.is_dir() or not any(source.glob('*_master.csv')):
            raise ValueError('Saved normalized baseline input missing: ' + str(source))
        required.extend(p for p in source.iterdir() if p.is_file())
    for name, expected in manifest['manual_hashes'].items():
        saved = folder/'manual_masters'/Path(name).name
        if not saved.is_file() or sha(saved) != expected:
            raise ValueError('Saved baseline manual does not match: ' + str(saved))
    required += [folder/'manifest.json', folder/'demand_predictions.csv',
                 folder/'alternative_predictions.csv']
    guards.update({str(p): sha(p) for p in required})
    return manifest, pair, guards


def legacy_projection(frame):
    """Diagnostic reconstruction only; never called by production prediction."""
    result = frame.sort_values(KEYS).copy()
    keys = ['ticket_id', 'landmark_at']
    result[['p_sold', 'p_deleted']] = result.groupby(keys)[['p_sold', 'p_deleted']].cummax()
    total = result.p_sold + result.p_deleted
    scale = total.clip(lower=1)
    result['p_sold'] /= scale
    result['p_deleted'] /= scale
    result['p_active'] = (1-result.p_sold-result.p_deleted).clip(lower=0)
    return result


def aligned(frame):
    if frame.duplicated(KEYS).any():
        raise ValueError('Duplicate diagnostic prediction keys')
    return frame.sort_values(KEYS).set_index(KEYS)


def compare_predictions(old, raw, corrected):
    old, raw, corrected = map(aligned, (old, raw, corrected))
    if not old.index.equals(raw.index) or not old.index.equals(corrected.index):
        raise ValueError('Diagnostic population changed; not a same-input comparison')
    for column in ['true_state', 'event_id', 'price', 'horizon_complete']:
        if not old[column].equals(raw[column]) or not old[column].equals(corrected[column]):
            raise ValueError('Diagnostic inputs/labels changed: ' + column)
    reconstructed = aligned(legacy_projection(raw.reset_index()))
    error = float(np.max(np.abs(reconstructed[PROBABILITIES].to_numpy()-old[PROBABILITIES].to_numpy())))
    if error > 1e-10:
        raise ValueError(f'Raw model predictions do not reconstruct the baseline: {error}')
    results = {}
    for h in sorted(old.index.get_level_values('horizon_days').unique()):
        a, b, c = [part.xs(h, level='horizon_days') for part in (old, raw, corrected)]
        valid = a.true_state.ge(0)
        results[str(h)] = {'labelled_rows': int(valid.sum()),
            **{name: score(part.loc[valid, 'true_state'].to_numpy(int),
                           part.loc[valid, PROBABILITIES].to_numpy(float))
               for name, part in [('before', a), ('raw', b), ('after', c)]}}
    violations = {}
    for name, frame in [('before', old), ('after', corrected)]:
        violations[name] = {}
        for col in ['p_sold', 'p_deleted']:
            wide = frame[col].unstack('horizon_days').sort_index(axis=1)
            violations[name][col] = int((np.diff(wide.to_numpy(), axis=1) < -1e-10).any(axis=1).sum())
    return {'legacy_reconstruction_max_error': error, 'horizons': results,
            'nonmonotonic_ticket_paths': violations}


def assert_unchanged_alternatives(old, new):
    old, new = map(aligned, (old, new))
    if not old.index.equals(new.index):
        raise ValueError('Alternative diagnostic population changed')
    # New diagnostic timing columns are allowed, but no saved outcome,
    # probability or existing data column may change.
    pd.testing.assert_frame_equal(old, new[old.columns], check_exact=False,
                                  rtol=1e-12, atol=1e-12)


def replay(baseline, check=False):
    print('[CHECK] frozen baseline, models, manuals, snapshots and saved inputs', flush=True)
    manifest, old_pair, guards = baseline_inputs(baseline)
    if check:
        return {'status': 'checked', 'guarded_files': len(guards), 'training_executed': False,
                'baseline': str(baseline), 'purpose': 'posthoc_diagnostic_not_independent_test'}
    folder = HERE/'artifacts'/('diagnostic_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    progress = Progress(folder/'progress.json')
    state = {key: manifest.get(key) for key in ['model_root', 'model_hashes', 'training_cutoff',
             'manual_hashes', 'snapshot_hashes', 'evaluation_horizons_days', 'label_readiness']}
    state.update(status='running', training_executed=False, baseline_run=str(baseline),
                 evaluation_purpose='posthoc_diagnostic_not_independent_test',
                 probability_projection_version=PROJECTION_VERSION,
                 alternative_predictions_verified_unchanged=True, stages={})
    # Hash code and every read-only dependency too. Do not declare completion
    # if another process edits the basis of this diagnostic during inference.
    for directory in [HERE, BASE/'demand_state_model', BASE/'alternative_arrival_model', BASE/'buy_timing_model']:
        guards.update({str(p): sha(p) for p in directory.glob('*.py')})
    semantic = ROOT/'semantic_feature_data'
    guards.update({str(semantic/name): sha(semantic/name)
                   for name in ['semantic_features.csv', 'semantic_manifest.json']})
    state['dependency_hashes'] = guards
    atomic_json(folder/'manifest.json', state)
    env = dict(os.environ, DECISION_ARTIFACT_ROOT=state['model_root'],
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    def stage(name, script, *args):
        progress.phase(name)
        state['stages'][name] = {'status': 'running'}
        atomic_json(folder/'manifest.json', state)
        run_stage([sys.executable, '-u', '-X', 'utf8', str(script), *map(str, args)],
                  HERE, folder/'run.log', env=env)
        state['stages'][name]['status'] = 'completed'
        atomic_json(folder/'manifest.json', state)
    try:
        pair = folder/old_pair.name
        pair.mkdir()
        state['pairs'] = [str(pair)]
        atomic_json(folder/'manifest.json', state)
        stage('demand frozen inference', HERE/'snapshot_worker.py', '--kind', 'demand',
              '--source', baseline/'inputs/0', '--target', baseline/'inputs/1',
              '--prices', old_pair/'fair_prices.csv', '--manual-dir', baseline/'manual_masters',
              '--output', pair/'demand_all.csv', '--raw-output', folder/'demand_raw.csv',
              '--horizons', *state['evaluation_horizons_days'])
        progress.phase('prove legacy reconstruction and compare corrected probabilities')
        comparison = compare_predictions(pd.read_csv(old_pair/'demand_all.csv'),
                        pd.read_csv(folder/'demand_raw.csv'), pd.read_csv(pair/'demand_all.csv'))
        stage('alternative dated opportunities', HERE/'snapshot_worker.py', '--kind', 'alternative',
              '--source', baseline/'inputs/0', '--target', baseline/'inputs/1',
              '--prices', old_pair/'fair_prices.csv', '--manual-dir', baseline/'manual_masters',
              '--output', pair/'alternative_all.csv', '--horizons', *state['evaluation_horizons_days'])
        assert_unchanged_alternatives(pd.read_csv(old_pair/'alternative_all.csv'),
                                     pd.read_csv(pair/'alternative_all.csv'))
        stage('coverage diagnosis', HERE/'coverage_diagnostics.py', '--run-folder', baseline,
              '--output', folder/'coverage_diagnostics.json')
        stage('summary and unchanged buy policy', HERE/'strict_summary.py', '--folder', folder, '--brief')
        comparison.update(training_executed=False, baseline_run=str(baseline),
                          evaluation_purpose=state['evaluation_purpose'],
                          original_report_preserved=True,
                          note='Bug-fix replay of a used period, NOT independent evidence of generalization.')
        atomic_json(folder/'comparison.json', comparison)
        verify_hashes(guards)
        state['status'] = 'completed'
        progress.finish()
    except BaseException as error:
        state.update(status='failed', error=str(error))
        progress.fail(error)
        raise
    finally:
        atomic_json(folder/'manifest.json', state)
    atomic_json(POINTER, {'folder': str(folder)})
    return {'status': 'completed', 'folder': str(folder),
            'comparison': str(folder/'comparison.json'), 'training_executed': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--results', action='store_true')
    args = p.parse_args()
    if args.results:
        folder = Path(json.loads(POINTER.read_text(encoding='utf-8'))['folder'])
        if json.loads((folder/'manifest.json').read_text(encoding='utf-8'))['status'] != 'completed':
            raise ValueError('Diagnostic replay is incomplete')
        result = json.loads((folder/'comparison.json').read_text(encoding='utf-8'))
    else:
        if not args.baseline:
            p.error('--baseline is required except with --results')
        result = replay(args.baseline.resolve(), args.check)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
