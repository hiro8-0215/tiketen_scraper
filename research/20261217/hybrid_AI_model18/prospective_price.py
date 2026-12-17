"""Predict the frozen price comparisons on as-of listings, before sales are known."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import heldout_price_evaluation as existing
import numpy as np
import pandas as pd

from config import MIN_PRICE, SEMANTIC_FEATURES_FILE
from provenance import digest, reference, read_json, save_joblib, write_json

from fit_first_common import HORIZONS
from frozen_candidate_round import MANUAL, USED, check_hashes
from holdout_endpoint_audit import fresh_active
from holdout_semantic_scope import generate_price, read_scope
from prospective_origin_predictions import read_source

MODELS = {
    '16': existing.BASE.parent.parent / 'references/a50c5b7786d3ceca08d7/model16.joblib',
    '18': existing.BASE / 'model18.joblib',
    '18_refined': existing.REFINEMENT / 'price_candidate.joblib',
}


def active_cases(universe, origin):
    active = fresh_active(universe, origin)
    active = active.loc[pd.to_numeric(active.price, errors='coerce').gt(0)].copy()
    # Only static text/event/group rules apply to candidate listings here.
    # A known sale and a cleaned *sale price* are required later for scoring.
    keep = existing.basic_clean(active.assign(status='sold', price=MIN_PRICE))
    return active.loc[keep.index].reset_index(drop=True)


def features_only(cases, origin):
    # Use the same source-time construction as the frozen diagnostic. Synthetic
    # fields satisfy its interface only; all are removed before feature building.
    rows, _ = existing.scoring_rows(cases.assign(observed_sold_price=MIN_PRICE,
            observed_sold_quantity=cases.quantity, label_observed_at=pd.NaT), origin)
    return rows


def source_inputs(scope, contract):
    _, plan, fixed = read_source(scope, contract)
    reg = read_json(contract.with_name('origin.json'))
    origin = pd.Timestamp(plan['start_jst'])
    if not pd.Timestamp(reg['registered_at_utc']) <= pd.Timestamp.now(tz='UTC') < (
            origin + pd.Timedelta(days=min(HORIZONS))).tz_localize('Asia/Tokyo'):
        raise ValueError('Price forecasts may only be sealed before the first horizon matures')
    price_hashes = {str(path): fixed['components']['price'][k] for k, path in MODELS.items()}
    check_hashes(price_hashes)
    raw = existing.load_raw(Path(plan['source']))
    ids = existing.identity_map([raw])
    universe = existing.source_market(raw, ids)
    return origin, universe, ids, active_cases(universe, origin), price_hashes


def seed_cache(folder, descriptions):
    path = folder / 'price_semantic_features.json'
    if path.exists():
        return
    old = read_json(SEMANTIC_FEATURES_FILE)
    wanted = set(descriptions)
    seed = {s: old[s] for s in wanted & old.keys() if old[s].get('semantic_available')}
    for receipt in USED:
        if not (receipt.parent / 'price_semantic_report.json').exists():
            continue
        read_scope(receipt.parent)
        proof = read_json(receipt.parent / 'price_semantic_report.json')
        cache = Path(proof['cache'])
        if proof['status'] != 'completed' or cache.parent != receipt.parent or digest(cache) != proof['sha256']:
            raise ValueError('An existing price cache does not match its scope')
        rows = read_json(cache)
        seed.update({s: rows[s] for s in (wanted - seed.keys()) & rows.keys()
                     if rows[s].get('semantic_available')})
    write_json(path, seed)


def run(scope, contract, batch):
    origin, universe, ids, active, guards = source_inputs(scope, contract)
    original, refined = (existing.joblib.load(MODELS[k]) for k in ('18', '18_refined'))
    ref = reference(original['reference_folder'])
    if (ref['hashes'] != original['reference_hashes']
            or ref['hashes']['model16.joblib'] != guards[str(MODELS['16'])]
            or max(pd.Timestamp(original['cutoff']), pd.Timestamp(refined['cutoff'])) >= origin):
        raise ValueError('Forecast source is not later than the frozen model training')
    development = existing.BASE / 'features.joblib'
    if digest(development) != read_json(existing.REFINEMENT/'report.json')['contract']['hashes']['features.joblib']:
        raise ValueError('Price training text groups cannot be verified')
    train = existing.joblib.load(development)[0]
    ref_ids = set(ref['population'].ticket_id) | set(ref['population'].logical_ticket_id)
    buyer = features_only(active, origin)
    known = existing.training_overlap(buyer, ids, set(original['train_ids']) | set(refined['train_ids']),
                                      ref_ids, set(train.duplicate_group) | set(original['train_groups']))
    buyer = buyer.loc[~known].reset_index(drop=True)
    if buyer.empty:
        raise ValueError('No unseen eligible price listings')
    folder = scope / 'price_origin'
    folder.mkdir(exist_ok=True)
    out, receipt = folder/'predictions.joblib', folder/'report.json'
    if out.exists() or receipt.exists():
        raise FileExistsError('The sealed price forecasts cannot be overwritten')
    descriptions = sorted(set(buyer.raw_description), key=lambda s: (len(s), s))
    seed_cache(folder, descriptions)
    generate_price(folder, descriptions, batch)
    sem = read_json(folder/'price_semantic_report.json')
    cache = Path(sem['cache'])
    if digest(cache) != sem['sha256']:
        raise ValueError('Price semantic cache changed')
    spec = read_json(existing.BASE/'spec.json')['input_manifest']
    manual = existing.manual_inputs(spec, MANUAL)
    with patch.object(existing.legacy_loader, 'SEMANTIC_FEATURES_FILE', cache), \
            patch.object(existing.legacy_loader, '_master', lambda name: pd.read_csv(manual[name])):
        x = existing.features(buyer, universe)
    if x.logical_id.duplicated().any() or set(x.logical_id) != set(buyer.logical_id):
        raise ValueError('Feature build changed the price input cohort')
    values = {'model16': existing.predict(ref['payload'], x), 'model18': existing.predict(original, x),
              'model18_refined': existing.predict_refined(refined, x),
              'past_event_median': x.event_prior_sold_median.fillna(train.price.median()).to_numpy(float),
              'asking_price_at_origin': x.asof_ask.to_numpy(float)}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('A price estimator returned non-finite predictions')
    forecast = x[['logical_id', 'ticket_id', 'event_id', 'asof_ask', 'quantity']].assign(**values)
    read_source(scope, contract)
    sealed = pd.Timestamp.now(tz='UTC')
    if sealed >= (origin + pd.Timedelta(days=min(HORIZONS))).tz_localize('Asia/Tokyo'):
        raise ValueError('Price inference missed the first-horizon seal deadline')
    check_hashes(guards)
    save_joblib(out, forecast)
    write_json(receipt, {'status': 'forecast_before_outcomes_matured', 'models': guards,
                         'origin_jst': str(origin), 'sealed_at_utc': str(sealed),
                         'contract_sha256': digest(contract), 'scope_sha256': digest(scope/'scope.json'),
                         'predictions_sha256': digest(out), 'semantic_sha256': sem['sha256'],
                         'observed_outcome_files_read': 0, 'rows': len(forecast),
                         'training_overlap_removed': int(known.sum())})
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    print(run(args.scope.resolve(), args.contract.resolve(), args.batch_size))
