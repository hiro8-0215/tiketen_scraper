"""Refit preselected decision recipes, without reading the new holdout."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from alternative_horizon_candidate import fit_estimator, training_parts
from demand_rank_candidate import EXCLUDED, make_models
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from progress import atomic_json
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
MODEL_NAMES = {'demand': 'demand_state_model', 'alternative': 'alternative_arrival_model'}
BASE = {'demand': 'multiclass', 'alternative': 'independent'}
CHOSEN = {'demand': 'factorized_shallow', 'alternative': 'pooled_shallow'}
RECIPES = {'demand': 'demand_rank_candidate/abdcdb35ab9c57f36338',
           'alternative': 'alternative_horizon_candidate/91e54508929edc677a35'}


def horizon_counts(frame, kind, cutoff):
    names = {h: f'{"state" if kind == "demand" else "alternative"}_{h}d' for h in HORIZONS}
    expected = {0, 1, 2} if kind == 'demand' else {0, 1}
    counts = {}
    for h, label in names.items():
        series = frame[label]
        if not series.isin([-1, *expected]).all():
            raise ValueError(f'Unexpected class in {label}')
        mature = series.ge(0)
        if (frame.loc[mature, 'landmark_at'] + pd.Timedelta(days=h)).gt(cutoff).any():
            raise ValueError(f'Known {label} appears after the certified training cutoff')
        if set(series[mature].unique()) != expected:
            raise ValueError(f'All confirmed classes are required in {label}')
        counts[str(h)] = {str(k): int(series.eq(k).sum()) for k in sorted(expected)}
    return counts


def fit_bundle(frame, kind, threads):
    from features import feature_profiles
    numeric, categorical = feature_profiles(frame.drop(columns=list(EXCLUDED.intersection(frame))))['semantic']
    ordered = numeric + categorical
    result = {BASE[kind]: {}, CHOSEN[kind]: {}}
    if kind == 'demand':
        for h in HORIZONS:
            target = frame[f'state_{h}d']
            known = target.ge(0)
            y = target.loc[known].to_numpy(int)
            x = frame.loc[known, ordered]
            for recipe in result:
                print(f'{kind}: {recipe}, {h} days, {len(x):,} rows', flush=True)
                result[recipe][str(h)] = make_models(recipe, numeric, categorical, x, y, threads)
    else:
        parts = training_parts(frame, ordered)
        for h, (x, y) in parts.items():
            print(f'{kind}: independent, {h} days, {len(x):,} rows', flush=True)
            result['independent'][str(h)] = fit_estimator(numeric, categorical, x, y, threads)
        x = pd.concat([x.assign(prediction_horizon=h) for h, (x, _) in parts.items()], ignore_index=True)
        y = pd.concat([y for _, y in parts.values()], ignore_index=True)
        weights = np.concatenate([np.full(len(y_h), len(y)/(len(HORIZONS)*len(y_h)))
                                  for _, y_h in parts.values()])
        print(f'{kind}: pooled_shallow, {len(x):,} rows', flush=True)
        result['pooled_shallow']['joint'] = fit_estimator(
            numeric + ['prediction_horizon'], categorical, x, y, threads,
            shallow=True, weights=weights)
    return {name: {'features': ordered, 'estimators': value} for name, value in result.items()}


def run(prepared, kind, threads):
    directory = HERE.parent / MODEL_NAMES[kind]
    sys.path.insert(0, str(directory))
    path = prepared / f'{kind}_observed.joblib'
    manifest = path.with_suffix('.manifest.json')
    selection = HERE / 'artifacts' / RECIPES[kind] / 'report.json'
    recipe = json.loads(selection.read_text(encoding='utf-8'))
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    if file_hash(path) != meta['frame_sha256'] or meta['kind'] != kind:
        raise ValueError('Training cohort does not match the observation manifest')
    if recipe['status'] != 'diagnostic_not_promoted' or recipe['selection'] != CHOSEN[kind]:
        raise ValueError('Candidate must be fixed by the archived pre-holdout experiment')
    guards = {str(p): file_hash(p) for p in [
        path, manifest, selection, Path(__file__), HERE / 'demand_rank_candidate.py',
        HERE / 'alternative_horizon_candidate.py', HERE / 'fit_first_common.py',
        *[directory / name for name in ['config.py', 'features.py', 'modeling.py']]]}
    contract = {'kind': kind, 'files': guards, 'threads': threads, 'baseline': BASE[kind],
                'candidate': CHOSEN[kind], 'horizons': list(HORIZONS)}
    folder = HERE / 'artifacts' / 'future_holdout_decision_models' / fingerprint('frozen', contract)[:20]
    folder.mkdir(parents=True, exist_ok=False)
    frame = joblib.load(path)
    cutoff = pd.Timestamp(frame.attrs['observation_cutoff'])
    if pd.isna(cutoff) or cutoff >= pd.Timestamp('2026-11-12'):
        raise ValueError('Only a cohort entirely earlier than the new holdout may be fitted')
    if (frame.duplicated(['ticket_id', 'landmark_at']).any()
            or frame[['ticket_id', 'landmark_at', 'duplicate_group']].isna().any().any()):
        raise ValueError('Ambiguous training cohort keys')
    counts = horizon_counts(frame, kind, cutoff)
    models = fit_bundle(frame, kind, threads)
    if any(file_hash(p) != digest for p, digest in guards.items()):
        raise ValueError('Training inputs changed during fit')
    bundle = folder / 'models.joblib'
    atomic_joblib(models, bundle)
    report = {'status': 'frozen_unscored', 'training_cutoff_jst': str(cutoff), 'contract': contract,
              'training_rows': len(frame), 'confirmed_labels_by_horizon': counts,
              'model_sha256': file_hash(bundle), 'holdout_files_read': 0}
    atomic_json(folder / 'report.json', report)
    print(f'Frozen {kind}: {folder}', flush=True)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--kind', choices=MODEL_NAMES, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    run(args.prepared.resolve(), args.kind, args.threads)
