"""Compare independent and pooled horizon models on time-certified arrivals."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from alternative_labels import AlternativeLabels
from demand_rank_candidate import EXCLUDED, logical_key
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from observation import arrival_records, coverage_records, read_snapshot, snapshot_end
from progress import atomic_json
from snapshot_inputs import identity_map
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / 'alternative_arrival_model'
ORIGINS = (6, 7)
RECIPES = ('independent', 'pooled_full', 'pooled_shallow')
KEYS = ['ticket_id', 'event_id', 'landmark_at', 'duplicate_group', 'price']


class LabelProgress:
    def phase(self, name, count):
        print(f'  {name} ({count:,})', flush=True)

    def update(self, _):
        pass


def poll_time(row):
    if row.get('observed_at_utc'):
        return pd.Timestamp(row['observed_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
    return pd.Timestamp(row.get('observed_at'))


def load_frozen_target(folder, context):
    import data_loader
    with patch.object(data_loader, 'SEMANTIC_FEATURES_FILE', context['semantic_features.csv']), \
         patch.object(data_loader, 'SEMANTIC_MANIFEST_FILE', context['semantic_manifest.json']), \
         patch.object(data_loader, '_read_manual',
                      lambda name: pd.read_csv(context[f'master_{name}.csv'], low_memory=False)):
        frame = data_loader.load_tickets(folder)
    frame.attrs = {}
    return frame


def reconstitute(frame, folders, i, context):
    from config import MIN_SAVINGS_PCT, MIN_SAVINGS_YEN, SEMANTIC_COMPARABLE_FIELDS
    links = [pd.read_csv(f / 'identity_links.csv', dtype=str).fillna('')
             for f in folders[:i+1]]
    identities = identity_map(links)
    target = read_snapshot(folders[i], identities).set_index('logical_id', verify_integrity=True)
    cutoff = snapshot_end(target)
    validation = frame[frame.landmark_at.eq(cutoff)].copy()
    if validation.empty or cutoff + pd.Timedelta(days=max(HORIZONS)) > pd.Timestamp(
            frame.attrs['observation_cutoff']):
        raise ValueError(f'No mature validation cohort: {i=} {cutoff}')
    target_tickets = load_frozen_target(folders[i], context)
    records = [r for r in coverage_records([folders[i]]) if poll_time(r) <= cutoff]
    first = arrival_records(folders[i], identities)
    validation_ids = {logical_key(r.event_id, r.ticket_id, identities)
                      for r in validation.itertuples()}
    historical = frame[(frame.landmark_at + pd.Timedelta(days=min(HORIZONS))).lt(cutoff)
                       & ~frame.duplicate_group.isin(validation.duplicate_group)].copy()
    historical = historical[[logical_key(r.event_id, r.ticket_id, identities) not in validation_ids
                             for r in historical.itertuples()]]
    moments = list(frame.landmark_at.sort_values().unique())
    if len(moments) != len(folders) or pd.Timestamp(moments[i]) != cutoff:
        raise ValueError('Source snapshot order no longer matches frozen inputs')
    certified = []
    for moment, source_rows in historical.groupby('landmark_at', sort=True):
        j = moments.index(moment)
        # IDs anywhere in the source snapshot are not new offers (including
        # listings that were already sold or excluded from the source features).
        known = {logical_key(r.event_id, r.ticket_id, identities) for r in links[j].itertuples()}
        arrivals = target.loc[~target.index.isin(known)]
        candidates = target_tickets[target_tickets.ticket_id.isin(arrivals.ticket_id)]
        print(f'source_{i} at {cutoff}; re-label {len(source_rows):,} rows from {moment}', flush=True)
        labeler = AlternativeLabels(candidates, arrivals, first, records, moment,
                                    ['quantity', 'ticket_type', 'name_type', *SEMANTIC_COMPARABLE_FIELDS],
                                    MIN_SAVINGS_YEN, MIN_SAVINGS_PCT, LabelProgress())
        source_rows = source_rows.copy()
        for h in HORIZONS:
            col = f'alternative_{h}d'
            if moment + pd.Timedelta(days=h) < cutoff:
                labels, _ = labeler.for_horizon(source_rows, h)
                source_rows[col] = labels
            else:
                source_rows[col] = -1
        certified.append(source_rows)
    if not certified:
        raise ValueError(f'No strictly earlier certified training rows for {cutoff}')
    return cutoff, pd.concat(certified, ignore_index=True), validation


def training_parts(training, features):
    parts = {}
    for h in HORIZONS:
        label = f'alternative_{h}d'
        known = training[label].isin([0, 1])
        y = training.loc[known, label].astype(int)
        if set(y.unique()) != {0, 1}:
            raise ValueError(f'{h}d lacks confirmed training classes: {y.value_counts().to_dict()}')
        parts[h] = (training.loc[known, features].copy(), y)
    return parts


def fit_estimator(n, c, x, y, threads, shallow=False, weights=None):
    from modeling import make_pipeline
    pipeline = make_pipeline(n, c)
    params = {'model__n_jobs': threads}
    if shallow:
        params.update(model__n_estimators=350, model__max_depth=5,
                      model__num_leaves=15, model__min_child_samples=60,
                      model__reg_lambda=3.0)
    pipeline.set_params(**params)
    return pipeline.fit(x, y, **({'model__sample_weight': weights} if weights is not None else {}))


def run_models(training, validation, recipes, threads):
    from features import feature_profiles
    from modeling import metrics, predict_positive_probability
    n, c = feature_profiles(training.drop(columns=list(EXCLUDED.intersection(training))))['semantic']
    features = n + c
    parts = training_parts(training, features)
    audit = {str(h): {'negative': int(y.eq(0).sum()), 'positive': int(y.eq(1).sum()),
                      'unknown': len(training)-len(y)} for h, (_, y) in parts.items()}
    prior = np.array([y.mean() for _, y in parts.values()])
    risks = {'constant_prior': np.tile(prior, (len(validation), 1))}
    models = {}
    for recipe in recipes:
        print(f'Fit {recipe}: {len(features)} features, certified counts={audit}', flush=True)
        if recipe == 'independent':
            estimators = {str(h): fit_estimator(n, c, x, y, threads)
                          for h, (x, y) in parts.items()}
            risks[recipe] = np.column_stack([predict_positive_probability(estimators[str(h)],
                                              validation[features]) for h in HORIZONS])
            models[recipe] = {'features': features, 'estimators': estimators}
        else:
            x = pd.concat([x.assign(prediction_horizon=h) for h, (x, _) in parts.items()],
                          ignore_index=True)
            y = pd.concat([y for _, y in parts.values()], ignore_index=True)
            # Balance total fit weight across horizons, preserving their own
            # positive/negative ratio. No data-dependent thresholds.
            weights = np.concatenate([np.full(len(y_h), len(y)/(len(HORIZONS)*len(y_h)))
                                      for _, y_h in parts.values()])
            estimator = fit_estimator(n + ['prediction_horizon'], c, x, y, threads,
                                      shallow=recipe.endswith('shallow'), weights=weights)
            risks[recipe] = np.column_stack([predict_positive_probability(estimator,
                validation[features].assign(prediction_horizon=h)) for h in HORIZONS])
            models[recipe] = {'features': features, 'joint_estimator': estimator}
    scores, outputs = {}, []
    for recipe, probabilities in risks.items():
        scores[recipe] = {}
        probabilities = np.maximum.accumulate(probabilities, axis=1)
        for j, h in enumerate(HORIZONS):
            y = validation[f'alternative_{h}d'].to_numpy(int)
            p = probabilities[:, j]
            if not np.isin(y, [-1, 0, 1]).all() or not (np.isfinite(p).all()
                    and (p >= 0).all() and (p <= 1).all()):
                raise ValueError('Invalid outcome or probability')
            row = {'unknown': int((y == -1).sum()), 'positive': int((y == 1).sum()),
                   'negative': int((y == 0).sum())}
            if row['positive'] and row['negative']:
                row.update(metrics(y[y >= 0], p[y >= 0]))
            else:
                row['status'] = 'insufficient_both_classes'
            scores[recipe][str(h)] = row
            outputs.append(validation[KEYS].assign(
                recipe=recipe, horizon_days=h, p_alternative=p, true_alternative=y,
                potential_savings=validation[f'potential_savings_{h}d']))
    return scores, audit, pd.concat(outputs, ignore_index=True), models


def select_recipe(scores):
    hs = [str(h) for h in HORIZONS if 'log_loss' in scores['independent'][str(h)]]
    if not hs:
        raise ValueError('No dual-class development horizon')
    return min(RECIPES, key=lambda r: (np.mean([scores[r][h]['log_loss'] for h in hs]), r))


def run(prepared, threads):
    sys.path.insert(0, str(MODEL_DIR))
    frame_path = prepared / 'alternative_observed.joblib'
    metadata = frame_path.with_suffix('.manifest.json')
    prep_manifest = prepared / 'manifest.json'
    prep = json.loads(prep_manifest.read_text(encoding='utf-8'))
    parent = Path(prep['parent_prepared'])
    meta = json.loads(metadata.read_text(encoding='utf-8'))
    if prep['status'] != 'completed' or meta['kind'] != 'alternative':
        raise ValueError('A completed frozen alternative cohort is required')
    folders = [parent / 'inputs' / f'source_{i}' for i in range(8)]
    context = {}
    for name in ['semantic_features.csv', 'semantic_manifest.json', 'master_venue.csv',
                 'master_tour.csv', 'master_artist.csv']:
        match, = (parent / 'frozen_context').glob(f'*_{name}')
        context[name] = match
    paths = [f / 'identity_links.csv' for f in folders]
    snapshots = {p for f in (folders[i] for i in ORIGINS) for p in f.iterdir() if p.is_file()}
    expected = {Path(p) for p in meta['input_hashes']
                if Path(p).parent in [folders[i] for i in ORIGINS]}
    if snapshots != expected:
        raise ValueError('Frozen snapshot inputs changed')
    paths += sorted(snapshots | set(context.values()))
    guards = {str(p): file_hash(p) for p in paths}
    if any(meta['input_hashes'].get(p) != digest for p, digest in guards.items()):
        raise ValueError('Frozen input hash mismatch')
    if file_hash(frame_path) != meta['frame_sha256']:
        raise ValueError('Frozen frame hash mismatch')
    code = list(map(lambda name: HERE / name,
                    ('alternative_labels.py', 'demand_rank_candidate.py', 'evidence_jsonl.py',
                     'fit_first_common.py', 'observation.py', 'snapshot_inputs.py')))
    code += [MODEL_DIR / name for name in ('config.py', 'data_loader.py', 'features.py', 'modeling.py')]
    guards.update({str(p): file_hash(p) for p in [*code, frame_path, metadata, prep_manifest, Path(__file__)]})
    contract = {'files': guards, 'threads': threads, 'origins': list(ORIGINS), 'recipes': list(RECIPES)}
    folder = HERE / 'artifacts' / 'alternative_horizon_candidate' / fingerprint('alternative_horizon_candidate', contract)[:20]
    folder.mkdir(parents=True, exist_ok=False)
    print(f'Isolated alternative run: {folder}', flush=True)
    frame = joblib.load(frame_path)
    if frame[KEYS].isna().any().any() or frame.duplicated(['ticket_id', 'landmark_at']).any():
        raise ValueError('Invalid frozen alternative cohort keys')
    report, rows = {}, []
    choice = None
    for i in ORIGINS:
        cutoff, training, valid = reconstitute(frame, folders, i, context)
        recipes = RECIPES if choice is None else tuple(dict.fromkeys(('independent', choice)))
        score, audit, predictions, models = run_models(training, valid, recipes, threads)
        report[str(i)] = {'cutoff': str(cutoff), 'training': audit, 'score': score}
        rows.append(predictions.assign(origin=f'source_{i}'))
        if choice is None:
            choice = select_recipe(score)
            print(f'Development choice: {choice}', flush=True)
    if any(file_hash(p) != digest for p, digest in guards.items()):
        raise ValueError('Inputs changed during the comparison')
    candidate, predictions = folder / 'candidate.joblib', folder / 'predictions.joblib'
    atomic_joblib(models[choice], candidate)
    atomic_joblib(pd.concat(rows, ignore_index=True), predictions)
    atomic_json(folder / 'report.json', {'status': 'diagnostic_not_promoted', 'selection': choice,
        'contract': contract, 'origins': report, 'candidate_sha256': file_hash(candidate),
        'predictions_sha256': file_hash(predictions),
        'limitations': 'Historical frozen manual/semantic context; unknowns not negatives; '
                       'single-class horizons are unscored; not an independent adoption test.'})
    return folder / 'report.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    print(run(args.prepared.resolve(), args.threads))
