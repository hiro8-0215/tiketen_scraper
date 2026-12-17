"""Frozen Model16/18 inference on a newly captured, shared price holdout."""
import argparse
import hashlib
from pathlib import Path
import re
import sys
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import legacy_loader
from config import ROOT, MODEL_DIR
from dataset import basic_clean, features
from experiments import predict
from modeling import metrics
from price_refinement import predict as predict_refined
from provenance import digest, fingerprint, read_json, reference, save_joblib, write_json

sys.path.insert(0, str(ROOT / 'decision_support_models' / 'future_validation'))
from snapshot_inputs import canonical_frame, identity_map, load_raw

V2 = MODEL_DIR / 'artifacts_v2'
BASE = V2 / 'backtest' / '9d565d7a2be7f4ff83d5'
REFINEMENT = V2 / 'price_refinement' / 'f58efac778c7a5877477'
SCOPE_ROOT = ROOT / 'decision_support_models/future_validation/artifacts/future_holdout_semantics'


def scoring_rows(cases, start):
    # Use outcomes only to define the fixed model-clean eligibility and target.
    labelled = cases.assign(status='sold', price=cases.observed_sold_price)
    labelled['group_slug'] = labelled.source_file.str.removesuffix('_master.csv')
    clean = basic_clean(labelled)
    outcome = clean[['logical_id', 'price', 'observed_sold_quantity', 'label_observed_at']].copy()
    buyer = cases.loc[cases.logical_id.isin(outcome.logical_id)].copy()
    asking = pd.to_numeric(buyer.price, errors='raise')
    buyer = buyer.drop(columns=['observed_sold_price', 'observed_sold_quantity', 'label_observed_at',
                               'sold_at', 'sold_at_source', 'public_ticket_status'])
    buyer = buyer.assign(price=np.nan, asof_ask=asking, prediction_at=start,
                         group_slug=buyer.source_file.str.removesuffix('_master.csv'))
    buyer['perf_date'] = pd.to_datetime(buyer.perf_date, errors='coerce')
    key = buyer.raw_description.fillna('').map(lambda text: re.sub(r'\s+', '', text).lower())
    buyer['_evaluation_text_group'] = key.map(lambda t: hashlib.sha1(t.encode('utf-8')).hexdigest())
    return buyer.reset_index(drop=True), outcome


def source_market(raw, identities):
    source = canonical_frame(raw, identities)
    source['group_slug'] = source.source_file.str.removesuffix('_master.csv')
    source['prediction_at'] = source.first_observed_at
    trusted = source.status.eq('sold') & source.observation_state.eq('sold_confirmed')
    trusted &= source.sold_at_source.eq('transition_observed') & source.sold_at.notna()
    source['label_observed_at'] = source.last_observed_at.where(trusted)
    source['timestamp_valid'] = source.label_observed_at.ge(source.first_observed_at)
    return source


def training_overlap(buyer, identities, train_ids, ref_ids, train_groups):
    # Match directly or through an observed alias in the two saved endpoints.
    banned = set()
    for key, logical in identities.items():
        event, _, ticket = key.partition('|ticket:')
        if ticket and (ticket in ref_ids or f'ticket:{ticket}' in train_ids):
            banned.add(logical)
        if '|created:' in key:
            event, _, stamp = key.partition('|created:')
            if f'created:{event}|{stamp}' in ref_ids:
                banned.add(logical)
    return (buyer.logical_id.isin(banned) | buyer.ticket_id.isin(ref_ids)
            | ('ticket:' + buyer.ticket_id).isin(train_ids)
            | buyer._evaluation_text_group.isin(train_groups))


def paired_mae_difference(frame, candidate, baseline, group='event_id'):
    """Uncertainty for the *difference* using the same held-out event blocks."""
    delta = (frame[candidate] - frame.price).abs() - (frame[baseline] - frame.price).abs()
    groups = delta.groupby(frame[group], sort=True).agg(['sum', 'count'])
    count = len(groups)
    interval = None
    if count > 1:
        random = np.random.default_rng(42)
        index = random.integers(0, count, size=(2000, count))
        resampled = groups['sum'].to_numpy()[index].sum(1) / groups['count'].to_numpy()[index].sum(1)
        interval = np.quantile(resampled, [0.025, 0.975]).tolist()
    return {'candidate_minus_baseline_yen': float(delta.mean()),
            'groups': count, 'grouped_ci95_yen': interval,
            'single_origin_and_few_event_caution': True}


def manual_inputs(spec, frozen=None):
    paths = {}
    for name in ('tour', 'venue', 'artist'):
        relative = f'手動_data/master_{name}.csv'
        required = spec.get(relative)
        if frozen is None:
            path = ROOT / relative
            if not required or digest(path) != required:
                raise ValueError('Manual metadata differs from Model18 training; use the exact frozen inputs')
        else:
            matches = [p for p in frozen.glob(f'*master_{name}.csv') if required and digest(p) == required]
            if len(matches) != 1:
                raise ValueError(f'Expected one matching frozen Model18 {name} table')
            path, = matches
        paths[name] = path
    return paths


def evaluate(scope, frozen_manual=None):
    if not scope.is_relative_to(SCOPE_ROOT) or not (scope / 'price_semantic_report.json').exists():
        raise ValueError('Need a completed isolated price semantic scope')
    plan = read_json(scope / 'scope.json')
    semantic = read_json(scope / 'price_semantic_report.json')
    cache = Path(semantic['cache'])
    case_path = scope / 'price_cases.joblib'
    if digest(case_path) != plan['outputs'][case_path.name] or digest(cache) != semantic['sha256']:
        raise ValueError('Holdout cases or semantic cache changed')
    actual_cache = read_json(cache)
    paths = [Path(p) for p in plan['contract']['manifests']]
    if any(digest(p) != plan['contract']['manifests'][str(p)] for p in paths):
        raise ValueError('Holdout snapshot manifests changed')
    start = pd.Timestamp(plan['start_jst'])
    base_path, refined_path = BASE / 'model18.joblib', REFINEMENT / 'price_candidate.joblib'
    original, refined = joblib.load(base_path), joblib.load(refined_path)
    development = BASE / 'features.joblib'
    refinement_record = read_json(REFINEMENT / 'report.json')
    development_hash = refinement_record['contract']['hashes']['features.joblib']
    if digest(development) != development_hash:
        raise ValueError('Full Model18 training text groups cannot be verified')
    training = joblib.load(development)[0]
    all_train_groups = set(training.duplicate_group)
    median_price = training.price.median()
    ref = reference(original['reference_folder'])
    if ref['hashes'] != original['reference_hashes']:
        raise ValueError('Frozen Model16 reference changed')
    if max(pd.Timestamp(original['cutoff']), pd.Timestamp(refined['cutoff'])) >= start:
        raise ValueError('The holdout must be later than both fits')
    spec = read_json(BASE / 'spec.json')['input_manifest']
    manual = manual_inputs(spec, frozen_manual)
    contract = {'scope': digest(scope / 'scope.json'), 'cache': semantic['sha256'],
                'development_text_groups_sha256': development_hash,
                'models': {'16': ref['hashes']['model16.joblib'], '18': digest(base_path),
                           '18_refined': digest(refined_path)},
                'manual': {k: digest(p) for k, p in manual.items()}, 'code': digest(Path(__file__))}
    raw_s, raw_t = load_raw(Path(plan['source'])), load_raw(Path(plan['target']))
    identities = identity_map([raw_s, raw_t])
    buyer, outcome = scoring_rows(joblib.load(case_path), start)
    reference_ids = set(ref['population'].ticket_id) | set(ref['population'].logical_ticket_id)
    known = training_overlap(buyer, identities,
                             set(original['train_ids']) | set(refined['train_ids']),
                             reference_ids, all_train_groups | set(original['train_groups']))
    buyer = buyer.loc[~known].reset_index(drop=True)
    if buyer.empty or not buyer.raw_description.isin(actual_cache).all():
        raise ValueError('No complete shared evaluation population')
    universe = source_market(raw_s, identities)
    with patch.object(legacy_loader, 'SEMANTIC_FEATURES_FILE', cache), \
            patch.object(legacy_loader, '_master', lambda name: pd.read_csv(manual[name])):
        x = features(buyer, universe)
    if set(x.logical_id) != set(buyer.logical_id) or x.logical_id.duplicated().any():
        raise ValueError('Feature build changed the holdout cohort')
    values = {'model16': predict(ref['payload'], x), 'model18': predict(original, x),
              'model18_refined': predict_refined(refined, x),
              'past_event_median': x.event_prior_sold_median.fillna(median_price).to_numpy(float),
              'asking_price_at_origin': x.asof_ask.to_numpy(float)}
    prediction = x[['logical_id', 'ticket_id', 'event_id', 'asof_ask', 'quantity']].copy()
    for name, result in values.items():
        if not np.isfinite(result).all():
            raise ValueError(f'{name} returned a non-finite price')
        prediction[name] = result
    prediction = prediction.merge(outcome, on='logical_id', validate='one_to_one')
    summary = {}
    for name in values:
        low = prediction.price.le(5000)
        summary[name] = {'all': metrics(prediction.price, prediction[name]),
                         'at_most_5000': metrics(prediction.loc[low, 'price'], prediction.loc[low, name])
                         if low.any() else None}
    differences = {f'{candidate}_vs_{baseline}': paired_mae_difference(prediction, candidate, baseline)
                   for candidate in ('model18', 'model18_refined')
                   for baseline in ('model16', 'past_event_median', 'asking_price_at_origin')}
    changed = prediction.price.ne(prediction.asof_ask)
    by_change = {name: {model: metrics(prediction.loc[mask, 'price'],
                                     prediction.loc[mask, model]) for model in values}
                 if mask.any() else None
                 for name, mask in [('same_posted_price', ~changed), ('changed_posted_price', changed)]}
    if (any(digest(manual[k]) != d for k, d in contract['manual'].items())
            or digest(cache) != semantic['sha256']):
        raise ValueError('Inference inputs changed during the run')
    folder = scope / 'price_holdout' / fingerprint(contract)[:20]
    folder.mkdir(parents=True, exist_ok=False)
    prediction_path = folder / 'predictions.joblib'
    save_joblib(prediction_path, prediction)
    report = {'status': 'diagnostic_not_promoted', 'rows': len(prediction), 'events': prediction.event_id.nunique(),
              'metrics': summary, 'case_rows_before_models': plan['price_rows'],
              'prediction_sha256': digest(prediction_path),
              'paired_mae_difference': differences, 'posted_price_change_diagnostics': by_change,
              'training_overlap_removed': int(known.sum()), 'contract': contract,
              'scope': 'Single frozen prediction origin; target is observed sale-state listing price, not payment. '
                       'Known IDs and Model18 training text groups removed; no tuning or training.'}
    write_json(folder / 'report.json', report)
    print(f'Price holdout report: {folder / "report.json"}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--frozen-manual', type=Path)
    args = parser.parse_args()
    print(evaluate(args.scope.resolve(), args.frozen_manual.resolve() if args.frozen_manual else None))
