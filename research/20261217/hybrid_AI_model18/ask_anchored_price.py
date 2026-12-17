"""Historical-only experiment for forecasting a listing's posted sale price."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from config import ROOT, MODEL_DIR
from dataset import basic_clean
from modeling import metrics
from provenance import digest, fingerprint, read_json, save_joblib, write_json

sys.path.insert(0, str(ROOT / 'decision_support_models' / 'future_validation'))
from holdout_endpoint_audit import fresh_active
from observation import read_snapshot, snapshot_end
from snapshot_inputs import identity_map

HORIZON = 7
HOLDOUT_START = pd.Timestamp('2026-11-12')
RECIPES = ('ask', 'residual_yen', 'residual_log')
FEATURES = ('asof_ask', 'days_since_listing', 'days_until_event', 'asof_quantity',
            'market_active_count', 'market_active_median', 'market_sold_median',
            'ask_to_active_median', 'ask_to_sold_median', 'description_length')


def get_snapshots(parent, manifest):
    paths = [parent / 'inputs' / f'source_{i}' for i in range(8)] + [parent / 'inputs' / 'target']
    guards = {str(p): digest(p) for folder in paths
              for p in [folder / 'identity_links.csv', folder / 'normalized_snapshot.json',
                        *sorted(folder.glob('*_master.csv'))]}
    if any(manifest['input_hashes'].get(p) != v for p, v in guards.items()):
        raise ValueError('Archived snapshot materials changed')
    links = [pd.read_csv(p / 'identity_links.csv', dtype=str).fillna('') for p in paths]
    mapping = identity_map(links)
    snapshots = {}
    for path in paths:
        frame = read_snapshot(path, mapping)
        now = snapshot_end(frame)
        if pd.isna(now) or now in snapshots or now >= HOLDOUT_START:
            raise ValueError(f'Snapshot must be distinct and earlier than November 12: {path}')
        # Retain only columns needed for listing features, identities and proof.
        snapshots[now] = frame[['logical_id', 'ticket_id', 'event_id', 'source_file',
                                'status', 'observation_state', 'sold_at_source',
                                'first_observed_at', 'last_observed_at', 'sold_at',
                                'perf_date', 'perf_time', 'price', 'quantity', 'raw_description']]
        print(f'Archived snapshot {now}: {len(frame):,} rows', flush=True)
    return dict(sorted(snapshots.items())), guards


def first_confirmed_sales(snapshots):
    observed = []
    for moment, frame in snapshots.items():
        mask = (frame.status.eq('sold') & frame.observation_state.eq('sold_confirmed')
                & frame.sold_at_source.eq('transition_observed') & frame.sold_at.le(moment))
        rows = frame.loc[mask, ['logical_id', 'sold_at', 'price', 'quantity']]
        observed.append(rows.assign(available_at=moment))
    rows = pd.concat(observed).sort_values('available_at', kind='stable').drop_duplicates('logical_id')
    return rows.rename(columns={'quantity': 'sold_quantity'})


def cohort(snapshots, horizon=HORIZON):
    outcome = first_confirmed_sales(snapshots)
    parts = []
    for start, frame in snapshots.items():
        deadline = start + pd.Timedelta(days=horizon)
        if deadline > max(snapshots):
            continue
        active = fresh_active(frame, start)
        active['asof_ask'] = pd.to_numeric(active.price, errors='coerce')
        active['asof_quantity'] = pd.to_numeric(active.quantity, errors='coerce')
        priced = active[active.asof_ask.gt(0)].copy()
        market = priced.groupby('event_id').asof_ask.agg(['median', 'size']).rename(columns={
            'median': 'market_active_median', 'size': 'market_active_count'})
        prior = frame.loc[frame.status.eq('sold') & frame.sold_at_source.eq('transition_observed')
                          & frame.sold_at.lt(start)].copy()
        prior['amount'] = pd.to_numeric(prior.price, errors='coerce')
        prior = prior.loc[prior.amount.gt(0)].groupby('event_id').amount.median()
        candidates = priced.drop(columns=['price', 'sold_at']).merge(
            outcome[outcome.sold_at.gt(start) & outcome.sold_at.le(deadline)],
            on='logical_id', validate='one_to_one').join(market, on='event_id')
        candidates['market_sold_median'] = candidates.event_id.map(prior)
        candidates['ask_to_active_median'] = candidates.asof_ask / candidates.market_active_median
        candidates['ask_to_sold_median'] = candidates.asof_ask / candidates.market_sold_median
        candidates['days_since_listing'] = (start-candidates.first_observed_at).dt.total_seconds()/86400
        candidates['days_until_event'] = (candidates.performance_at-start).dt.total_seconds()/86400
        candidates['description_length'] = candidates.raw_description.str.len()
        candidates['group_slug'] = candidates.source_file.str.removesuffix('_master.csv')
        candidates['duplicate_group'] = candidates.raw_description.str.replace(
            r'\s+', '', regex=True).str.lower().map(lambda t: hashlib.sha1(t.encode('utf-8')).hexdigest())
        # A price revision is not directly comparable if the ticket quantity
        # changed. This filter is common to every scored strategy.
        comparable = candidates.asof_quantity.eq(pd.to_numeric(candidates.sold_quantity, errors='coerce'))
        candidates = basic_clean(candidates.loc[comparable].assign(status='sold'))
        parts.append(candidates[['logical_id', 'event_id', 'duplicate_group', 'price',
                                 'available_at', *FEATURES]].assign(origin=start))
    result = pd.concat(parts, ignore_index=True)
    if result.duplicated(['origin', 'logical_id']).any():
        raise ValueError('Repeated observed price key')
    return result


def prior_rows(frame, valid, origin):
    return frame.loc[frame.origin.lt(origin) & frame.available_at.lt(origin)
                     & ~frame.logical_id.isin(valid.logical_id)
                     & ~frame.duplicate_group.isin(valid.duplicate_group)]


def fit(frame, recipe):
    if recipe == 'ask':
        return None
    if recipe not in RECIPES or frame.empty:
        raise ValueError('Missing historical rows or unknown price recipe')
    ask, value = frame.asof_ask, frame.price
    label = value - ask if recipe == 'residual_yen' else np.log(value / ask)
    model = LGBMRegressor(objective='regression_l1', n_estimators=120, max_depth=3,
                          num_leaves=7, min_child_samples=16, learning_rate=.04,
                          reg_lambda=3., n_jobs=4, random_state=42, verbosity=-1)
    return model.fit(frame[list(FEATURES)], label)


def predict(model, frame, recipe):
    own = frame.asof_ask.to_numpy(float)
    if recipe == 'ask':
        return own
    delta = model.booster_.predict(frame[list(FEATURES)], num_threads=4)
    root = own + delta if recipe == 'residual_yen' else own * np.exp(delta)
    return np.maximum(root, 1.)


def run(prepared):
    meta = prepared / 'demand_observed.manifest.json'
    parent = Path(read_json(prepared / 'manifest.json')['parent_prepared'])
    snapshots, guards = get_snapshots(parent, read_json(meta))
    frame = cohort(snapshots)
    anchors = sorted(frame.origin.unique())[-3:]
    if len(anchors) != 3:
        raise ValueError('Require two historical selection origins and one later diagnostic origin')
    records, scores = [], []
    selection = None
    for i, origin in enumerate(anchors):
        valid = frame[frame.origin.eq(origin)].copy()
        past = prior_rows(frame, valid, origin)
        if len(past) < 30 or len(valid) < 10:
            raise ValueError(f'Insufficient verified comparison examples: {origin}, train={len(past)}, valid={len(valid)}')
        names = RECIPES if i < 2 else tuple(dict.fromkeys(('ask', selection)))
        row = {'origin': str(origin), 'train_rows': len(past), 'validation_rows': len(valid),
               'identical_ask_and_sale': int(valid.price.eq(valid.asof_ask).sum()), 'scores': {}}
        print(f'{origin}: train={len(past)}, validation={len(valid)}', flush=True)
        for recipe in names:
            values = predict(fit(past, recipe), valid, recipe)
            row['scores'][recipe] = metrics(valid.price, values)
            valid[recipe] = values
        scores.append(row)
        records.append(valid)
        if i == 1:
            combined = pd.concat(records)
            selection = min(RECIPES, key=lambda r: (np.abs(combined[r]-combined.price).mean(),
                                                     RECIPES.index(r)))
    if any(digest(p) != v for p, v in guards.items()):
        raise ValueError('Frozen historical materials changed during comparison')
    contract = {'files': guards, 'horizon': HORIZON, 'features': list(FEATURES),
                'code_sha256': digest(Path(__file__)), 'excluded_november_12_19': True}
    folder = MODEL_DIR/'artifacts_v2'/'ask_anchored_price'/fingerprint(contract)[:20]
    folder.mkdir(parents=True, exist_ok=False)
    prediction_file = folder / 'historical_predictions.joblib'
    save_joblib(prediction_file, pd.concat(records, ignore_index=True))
    final = {'recipe': selection, 'features': FEATURES, 'model': fit(frame, selection),
             'training_cutoff': str(max(snapshots)), 'horizon_days': HORIZON}
    save_joblib(folder / 'candidate.joblib', final)
    result = {'status': 'historical_diagnostic_not_promoted', 'training_cutoff': str(max(snapshots)),
              'candidate': selection, 'observed_cases': len(frame), 'scored_origins': scores,
              'prediction_sha256': digest(prediction_file), 'contract': contract,
              'scope': 'Seven-day sale-conditioned posted price; development only; '
                       'no November 12–19 holdout files were opened.'}
    write_json(folder / 'report.json', result)
    print(f'Anchored price diagnostic: {folder}', flush=True)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    run(parser.parse_args().prepared.resolve())
