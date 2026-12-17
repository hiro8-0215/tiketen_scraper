"""Replay cutoffs and compare demand ranking models without promoting them."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from demand_observations import ActiveObservationIndex, label_with_active_evidence
from demand_refinement_metrics import ranking_at_fraction
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from observation import coverage_records, read_snapshot, snapshot_end
from progress import atomic_json
from snapshot_inputs import identity_map
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / 'demand_state_model'
KEYS = ['ticket_id', 'event_id', 'landmark_at']
# Acquisition/identity bookkeeping is not a stable listing attribute. In
# particular, pandas dtype inference must not decide whether a field can leak.
EXCLUDED = {
    'canonical_ticket_id', 'identity_first_observed_at', 'state_checked_at',
    'absence_first_observed_at', 'first_observed_source', 'sold_at_source',
    'status_source', 'observation_state', 'public_ticket_status', 'public_event_id',
    'api_description', 'description_checked_at', 'description_source',
    'description_is_full', 'content_checked_at', 'price_source',
}
ORIGINS = ('source_6', 'source_7')
RECIPES = ('multiclass', 'factorized', 'factorized_shallow')


def validate_frame(frame):
    labels = [-1, 0, 1, 2]
    if (frame.empty or frame.duplicated(['ticket_id', 'landmark_at']).any()
            or frame[KEYS + ['duplicate_group']].isna().any().any()
            or any(frame[c].astype(str).str.strip().eq('').any()
                   for c in ['ticket_id', 'event_id', 'duplicate_group'])
            or frame.landmark_at.dt.tz is not None):
        raise ValueError('Missing or ambiguous frozen demand keys/groups/times')
    for h in HORIZONS:
        if not frame[f'state_{h}d'].isin(labels).all():
            raise ValueError(f'Unexpected class at {h}d')


def eligible_training(frame, validation, cutoff, horizon):
    """Purge evaluated groups and ids, and require a completed window."""
    return frame.loc[
        (frame.landmark_at + pd.Timedelta(days=horizon)).lt(cutoff)
        & ~frame.duplicate_group.isin(validation.duplicate_group)
        & ~frame.ticket_id.isin(validation.ticket_id)
    ].copy()


def logical_key(event_id, ticket_id, identities):
    # Frozen physical_cohorts replaces the bare site code with an event-scoped
    # union key. Do not prepend the event a second time.
    key = str(ticket_id)
    if not key.startswith((f'{event_id}|ticket:', f'{event_id}|created:')):
        key = f'{event_id}|ticket:{key}'
    return identities.get(key, key)


def resolve_labels(frame, cutoff, deadline_days, final, identities, active_index):
    labels = []
    for row in frame.itertuples(index=False):
        deadline = row.landmark_at + pd.Timedelta(days=deadline_days)
        if (deadline >= cutoff or
                (pd.notna(row.performance_at) and row.performance_at <= deadline)):
            labels.append(-1)
            continue
        logical = logical_key(row.event_id, row.ticket_id, identities)
        later = final.loc[logical] if logical in final.index else None
        labels.append(label_with_active_evidence(
            row, later, row.landmark_at, deadline_days, active_index, logical))
    return np.asarray(labels, dtype=int)


def make_models(recipe, numeric, categorical, x, y, threads):
    from modeling import make_pipeline

    def fit(train_x, target, binary):
        pipeline = make_pipeline(numeric, categorical)
        classifier = pipeline.named_steps['model']
        parameters = dict(classifier.get_params(), n_jobs=threads)
        if binary:
            parameters['objective'] = 'binary'
            # Do not pass a multiclass-only parameter to a binary Booster.
            parameters.pop('num_class', None)
        if recipe == 'factorized_shallow':
            parameters.update(n_estimators=300, num_leaves=15, max_depth=5,
                              min_child_samples=60, reg_lambda=3.0)
        pipeline.set_params(model=type(classifier)(**parameters))
        return pipeline.fit(train_x, target)

    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError('Demand training must include confirmed active/sold/deleted')
    if recipe == 'multiclass':
        return (fit(x, y, binary=False),)
    if recipe not in RECIPES:
        raise ValueError(f'Unknown recipe: {recipe}')
    unsold = y != 1
    return (fit(x, (y == 1).astype(int), binary=True),
            fit(x.iloc[unsold], (y[unsold] == 2).astype(int), binary=True))


def factorize(sold, deleted_given_unsold):
    return np.column_stack([(1 - sold) * (1 - deleted_given_unsold),
                            sold, (1 - sold) * deleted_given_unsold])


def predict(models, x):
    def p(model):
        prepare, lgbm = model.named_steps['prepare'], model.named_steps['model']
        return lgbm.booster_.predict(prepare.transform(x), num_threads=lgbm.n_jobs)

    return p(models[0]) if len(models) == 1 else factorize(*map(p, models))


def scores(validation, risks):
    from probability_paths import project_probability_paths
    projected = np.clip(project_probability_paths(np.stack(risks, axis=1)), 0, 1)
    report, parts = {}, []
    for j, h in enumerate(HORIZONS):
        rows = validation[KEYS + ['duplicate_group']].copy()
        rows['horizon_days'], rows['horizon_complete'] = h, True
        rows['true_state'] = validation[f'state_{h}d']
        rows[['p_active', 'p_sold', 'p_deleted']] = projected[:, j, :]
        observed = rows.true_state.ge(0).to_numpy()
        y = rows.true_state.to_numpy(int)[observed]
        p = projected[observed, j, :]
        if len(np.unique(y)) != 3:
            raise ValueError(f'Holdout {h}d has too few confirmed classes')
        report[str(h)] = {
            'log_loss': float(log_loss(y, p, labels=[0, 1, 2])),
            'sold_ap': float(average_precision_score(y == 1, p[:, 1])),
            'sold_prevalence_observed': float((y == 1).mean()),
            'confirmed_counts': {str(c): int((y == c).sum()) for c in (0, 1, 2)},
            'top_10_percent': ranking_at_fraction(rows),
        }
        parts.append(rows)
    return report, pd.concat(parts, ignore_index=True)


def select_recipe(reports):
    # Balanced across horizons; do not improve rank by wrecking probabilities.
    def mean(recipe, field):
        return np.mean([reports[recipe][str(h)][field] for h in HORIZONS])

    baseline = mean('multiclass', 'log_loss')
    ready = [r for r in RECIPES if mean(r, 'log_loss') <= baseline * 1.02]
    return min(ready, key=lambda r: (-mean(r, 'sold_ap'), mean(r, 'log_loss'), r))


def replay(frame, target_folder, origin, threads, recipes, prior_folders):
    from features import feature_profiles

    links = [pd.read_csv(p / 'identity_links.csv', dtype=str).fillna('')
             for p in prior_folders]
    identities = identity_map(links)
    final = read_snapshot(target_folder, identities)
    cutoff = snapshot_end(final)
    validation = frame.loc[frame.landmark_at.eq(cutoff)].copy()
    if validation.empty or cutoff + pd.Timedelta(days=max(HORIZONS)) > pd.Timestamp(
            frame.attrs['observation_cutoff']):
        raise ValueError(f'No mature frozen validation cohort for {origin}: {cutoff}')
    final = final.set_index('logical_id', verify_integrity=True)
    logical_validation = {logical_key(r.event_id, r.ticket_id, identities)
                          for r in validation.itertuples()}
    # Alias purge is in addition to the frozen cross-origin text group purge.
    allowed = [logical_key(r.event_id, r.ticket_id, identities) not in logical_validation
               for r in frame.itertuples()]
    pool = frame.loc[allowed]
    index = ActiveObservationIndex(coverage_records([target_folder]), identities, cutoff=cutoff)
    risks = {r: [] for r in (*recipes, 'constant_prior')}
    bundles = {r: {} for r in recipes}
    audits = {}
    for h in HORIZONS:
        train = eligible_training(pool, validation, cutoff, h)
        inferred = resolve_labels(train, cutoff, h, final, identities, index)
        available = inferred >= 0
        y = inferred[available]
        train = train.iloc[available]
        n, c = feature_profiles(train.drop(columns=list(EXCLUDED.intersection(train))))['semantic']
        names = n + c
        print(f'{origin} {h}d: {len(train):,} past-certified rows, '
              f'{len(validation):,} predictions, {len(names)} features', flush=True)
        audits[str(h)] = {'rows': len(train), 'origin_times': int(train.landmark_at.nunique()),
                          'classes': {str(k): int((y == k).sum()) for k in range(3)},
                          'groups': int(train.duplicate_group.nunique()), 'features': names}
        for recipe in recipes:
            models = make_models(recipe, n, c, train[names], y, threads)
            bundles[recipe][str(h)] = {'features': names, 'models': models}
            risks[recipe].append(predict(models, validation[names]))
        risks['constant_prior'].append(np.tile(np.bincount(y, minlength=3) / len(y),
                                                (len(validation), 1)))
    reports, outputs = {}, []
    for recipe, values in risks.items():
        reports[recipe], rows = scores(validation, values)
        outputs.append(rows.assign(recipe=recipe, origin=origin))
    return {'cutoff': str(cutoff), 'training': audits, 'scores': reports,
            'polls': index.audit}, pd.concat(outputs, ignore_index=True), bundles


def run(prepared, threads):
    sys.path.insert(0, str(MODEL_DIR))
    path = prepared / 'demand_observed.joblib'
    meta_path = path.with_suffix('.manifest.json')
    prep_meta = prepared / 'manifest.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    prep = json.loads(prep_meta.read_text(encoding='utf-8'))
    parent = Path(prep['parent_prepared'])
    if prep['status'] != 'completed' or meta['kind'] != 'demand':
        raise ValueError('Expected completed frozen repaired demand cohort')
    folders = [parent / 'inputs' / f'source_{i}' for i in range(8)]
    files = [path, meta_path, prep_meta, Path(__file__), MODEL_DIR / 'modeling.py',
             MODEL_DIR / 'config.py', MODEL_DIR / 'features.py', MODEL_DIR / 'probability_paths.py',
             HERE / 'demand_observations.py', HERE / 'demand_refinement_metrics.py',
             HERE / 'observation.py', HERE / 'snapshot_inputs.py', HERE / 'evidence_jsonl.py',
             HERE / 'fit_first_common.py']
    files += [f / 'identity_links.csv' for f in folders]
    snapshot_files = {p for f in folders[-2:] for p in f.iterdir()
                      if p.is_file() and p.name != 'identity_links.csv'}
    expected_snapshot_files = {p for name in meta['input_hashes'] for p in (Path(name),)
                               if p.parent in folders[-2:] and p.name != 'identity_links.csv'}
    if snapshot_files != expected_snapshot_files:
        raise ValueError('Frozen snapshot files are missing or have unexpected additions')
    files += sorted(snapshot_files)
    guards = {str(p): file_hash(p) for p in files}
    for p in files:
        if p.is_relative_to(parent / 'inputs') and meta['input_hashes'].get(str(p)) != guards[str(p)]:
            raise ValueError(f'Frozen input differs from cohort manifest: {p}')
    if guards[str(path)] != meta['frame_sha256']:
        raise ValueError('Frozen frame differs from its manifest')
    contract = {'inputs': guards, 'threads': threads, 'recipes': list(RECIPES),
                'origins': list(ORIGINS), 'horizons': list(HORIZONS)}
    root = HERE / 'artifacts' / 'demand_rank_candidate'
    folder = root / fingerprint('demand_rank_candidate', contract)[:20]
    folder.mkdir(parents=True, exist_ok=False)
    print(f'Isolated demand run: {folder}', flush=True)
    frame = joblib.load(path)
    validate_frame(frame)
    early, early_rows, _ = replay(frame, folders[6], ORIGINS[0], threads, RECIPES, folders[:7])
    choice = select_recipe(early['scores'])
    print(f'Development candidate: {choice}', flush=True)
    selected = tuple(dict.fromkeys(('multiclass', choice)))
    late, late_rows, bundles = replay(frame, folders[7], ORIGINS[1], threads, selected, folders)
    if any(file_hash(p) != expected for p, expected in guards.items()):
        raise ValueError('An input changed during the replay')
    atomic_joblib(bundles[choice], folder / 'candidate_at_later_origin.joblib')
    atomic_joblib(pd.concat([early_rows, late_rows], ignore_index=True), folder / 'predictions.joblib')
    report = {'status': 'diagnostic_not_promoted', 'selection': choice, 'contract': contract,
              'development': early, 'held_later': late,
              'candidate_sha256': file_hash(folder / 'candidate_at_later_origin.joblib'),
              'predictions_sha256': file_hash(folder / 'predictions.joblib'),
              'limitations': 'Historical frozen prices and manual context; previously inspected '
                             'origins; metrics conditional on confirmed outcomes; not current deployment.'}
    atomic_json(folder / 'report.json', report)
    return folder / 'report.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    print(run(args.prepared.resolve(), args.threads))
