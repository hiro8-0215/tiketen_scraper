"""Rebuild decision features with pinned new metadata and keep labels fixed."""
import argparse
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import pandas as pd

import evaluate_frozen_holdout as frozen
from demand_rank_candidate import logical_key
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from manual_features import join_manual_features
from manual_metadata_audit import tables
from progress import atomic_json
from snapshot_inputs import pair_identities
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / 'artifacts'
BASELINE = {'demand': 'multiclass', 'alternative': 'independent'}
LABEL = {'demand': 'true_state', 'alternative': 'true_alternative'}


def match_labels(features, predictions, kind, start, end):
    keys = ['ticket_id', 'event_id', 'landmark_at']
    if (features.duplicated(keys).any() or
            not features.landmark_at.eq(start).all()):
        raise ValueError('Ambiguous or wrong source feature origin')
    data = predictions.loc[predictions.recipe.eq(BASELINE[kind])]
    if not data.landmark_at.eq(start).all() or set(data.horizon_days.unique()) != set(HORIZONS):
        raise ValueError('Baseline predictions do not cover the fixed origin and horizons')
    result = features.copy()
    prefix = 'state' if kind == 'demand' else 'alternative'
    width = 3 if kind == 'demand' else 2
    counts = {}
    for h in HORIZONS:
        cohort = data.loc[data.horizon_days.eq(h)]
        columns = keys + ['price', LABEL[kind]]
        if kind == 'alternative':
            columns += ['potential_savings']
        source = features[keys + ['price']].assign(_position=range(len(features)))
        matched = source.merge(cohort[columns], on=keys, how='outer',
                       validate='one_to_one', suffixes=('', '_saved'), indicator=True)
        keys_ok = matched._merge.eq('both')
        prices_ok = matched.price.eq(matched.price_saved) | (matched.price.isna() & matched.price_saved.isna())
        labels_ok = matched[LABEL[kind]].isin([-1, *range(width)])
        if not (keys_ok & prices_ok & labels_ok).all():
            raise ValueError(f'Mismatch at {h}d: unmatched keys={(~keys_ok).sum()}, '
                             f'changed prices={(keys_ok & ~prices_ok).sum()}, '
                             f'invalid labels={(keys_ok & ~labels_ok).sum()}')
        matched = matched.sort_values('_position')
        y = matched[LABEL[kind]].to_numpy(int)
        if (start + pd.Timedelta(days=h) > end) and (y >= 0).any():
            raise ValueError(f'Archived labels are not mature at {h}d')
        result[f'{prefix}_{h}d'] = y
        if kind == 'alternative':
            # Match the model's existing target exclusion prefix.
            result[f'potential_savings_{h}d'] = matched.potential_savings.to_numpy(float)
        counts[str(h)] = {str(c): int((y == c).sum()) for c in range(-1, width)}
    return result, counts


def run(scope, bundle, kind, output):
    sys.path.insert(0, str(HERE.parent / frozen.MODEL_DIRS[kind]))
    import data_loader
    metadata = frozen.read_json(bundle / 'report.json')
    paths = {k: bundle / f'master_{k}.csv' for k in ('artist', 'venue', 'tour')}
    raw = {k: p.read_bytes() for k, p in paths.items()}
    if {k: hashlib.sha256(b).hexdigest() for k, b in raw.items()} != metadata['contract']['new']:
        raise ValueError('New manual inputs have changed')
    masters = tables(raw)
    _, plan = frozen.read_scope(scope)
    archived_path = scope / f'{kind}_holdout_predictions.joblib'
    archive = frozen.read_json(scope / f'{kind}_holdout_report.json')
    if file_hash(archived_path) != archive['predictions_sha256']:
        raise ValueError('Archived decisions do not match their report')
    start, end = pd.Timestamp(plan['start_jst']), pd.Timestamp(plan['end_jst'])
    if (str(start) != archive['origin_jst'] or str(end) != archive['target_jst']):
        raise ValueError('Archived labels use another scope')
    source, target, files = frozen.input_paths(scope, plan)
    guards = {str(p): file_hash(p) for p in (scope/'scope.json', archived_path,
              scope/f'{kind}_holdout_report.json', scope/'normalized_snapshots.json',
              bundle/'report.json', Path(__file__), HERE/'manual_features.py',
              Path(data_loader.__file__), Path(frozen.__file__), *paths.values(), *files.values())}
    if kind == 'demand':
        # Preserve the same frozen Model16 feature for the ablation.
        guards.update({str(p): file_hash(p) for p in (scope/'holdout_fair_price.joblib',
                                                     scope/'holdout_fair_price.json')})
    spec = {'kind': kind, 'guards': guards, 'start_jst': str(start), 'end_jst': str(end),
            'manual_capture': metadata['feature_capture_jst']}
    dest = output / fingerprint('decision_refresh_frames', spec)[:20]
    if dest.exists():
        saved = frozen.read_json(dest/'report.json')
        if saved['contract'] != spec or file_hash(dest/'features.joblib') != saved['features_sha256']:
            raise ValueError('Stored refreshed decision features differ from their report')
        return dest
    name = 'merge_manual_masters' if kind == 'demand' else '_merge_manual'
    with patch.object(data_loader, name, lambda f: join_manual_features(f, masters)):
        features = frozen.source_features(kind, source, scope, files, start, paths)
    ids = pair_identities([source, target])
    features['source_ticket_id'] = features.ticket_id
    features['ticket_id'] = [logical_key(e, t, ids)
                             for e, t in zip(features.event_id, features.ticket_id)]
    saved, counts = match_labels(features, joblib.load(archived_path), kind, start, end)
    if any(file_hash(p) != digest for p, digest in guards.items()):
        raise ValueError('A guarded input changed during feature extraction')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='decision_refresh_', dir=output) as scratch:
        folder = Path(scratch) / 'result'
        folder.mkdir()
        path = folder / 'features.joblib'
        atomic_joblib(saved, path)
        atomic_json(folder/'report.json', {
            'status': 'retrospective_features_no_fit', 'contract': spec, 'scope': str(scope),
            'rows': len(saved), 'counts': counts, 'features_sha256': file_hash(path),
            'historical_manual_availability_verified': False, 'price_bridge': 'original_fixed_model16',
        })
        folder.rename(dest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=BASELINE, required=True)
    for opt in ('scope', 'bundle'):
        parser.add_argument('--'+opt, type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ARTIFACTS/'decision_refresh_features')
    args = parser.parse_args()
    print(run(args.scope.resolve(), args.bundle.resolve(), args.kind, args.output.resolve()))
