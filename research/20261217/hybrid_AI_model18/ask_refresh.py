"""Build a separate, ask-conditioned posted price forecast from dated observations."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from ask_anchored_price import FEATURES, HORIZON, first_confirmed_sales, fresh_active, snapshot_end
from config import ROOT, MODEL_DIR
from dataset import basic_clean
from modeling import metrics
from provenance import digest, fingerprint, read_json, save_joblib, write_json
from manual_features import join_manual_features
from manual_metadata_audit import tables
from snapshot_inputs import canonical_frame, identity_map, load_raw

DECISION = ROOT / 'decision_support_models/future_validation'
MANUAL = ('artist', 'tour', 'venue')
IDENTITY = ('event_id', 'ticket_id', 'created_at_unix', 'observation_state', 'canonical_ticket_id')
COLS = ['logical_id', 'ticket_id', 'event_id', 'venue', 'source_file', 'status',
        'observation_state', 'sold_at_source', 'first_observed_at', 'last_observed_at',
        'sold_at', 'perf_date', 'perf_time', 'price', 'quantity', 'raw_description']
MANUAL_FEATURES = ('base_price', 'log_capacity', 'total_stages', 'ask_to_face',
                   'days_from_lottery', 'is_first_tour_day', 'is_last_tour_day')
RECIPES = ('asking_price', 'shrunk_median', 'residual', 'residual_manual')
WINDOW = pd.Timedelta(days=HORIZON)


def load_manual(bundle):
    metadata = read_json(bundle / 'report.json')
    raw = {name: (bundle / f'master_{name}.csv').read_bytes() for name in MANUAL}
    if {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()} != metadata['contract']['new']:
        raise ValueError('Unexpected manual metadata version')
    return tables(raw), metadata


def read_history(prepared, newer, cutoff):
    hashes = read_json(prepared / 'demand_observed.manifest.json')['input_hashes']
    parent = Path(read_json(prepared / 'manifest.json')['parent_prepared']) / 'inputs'
    earlier = [parent / f'source_{i}' for i in range(8)] + [parent / 'target']
    guards, links, frames = {}, [], {}
    for folder in [*earlier, *newer]:
        if folder in earlier:
            inputs = [folder / name for name in ('identity_links.csv', 'normalized_snapshot.json')]
            expected = {Path(p) for p in hashes if Path(p).parent == folder and p.endswith('_master.csv')}
            if not expected or set(folder.glob('*_master.csv')) != expected:
                raise ValueError(f'Archived CSV files do not match: {folder}')
            for p in [*inputs, *sorted(expected)]:
                value = digest(p)
                if value != hashes.get(str(p)):
                    raise ValueError(f'Archived source hash differs: {p}')
                guards[str(p)] = value
            evidence = pd.read_csv(inputs[0], dtype=str).fillna('')
            raw = load_raw(folder)
        else:
            proof = folder / 'snapshot_evidence.json'
            guards[str(proof)] = digest(proof)
            raw = load_raw(folder)
            evidence = raw[[c for c in IDENTITY if c in raw]]
        local = canonical_frame(raw, identity_map([evidence]))
        moment = snapshot_end(local)
        if pd.isna(moment) or moment > cutoff or moment in frames:
            raise ValueError(f'Unexpected or duplicate observation time: {moment} ({folder.name})')
        frames[moment] = local[COLS].copy()
        links.append(evidence)
        print(f'{folder.name}: {moment} JST, {len(local):,} distinct rows', flush=True)
    if max(frames) != cutoff:
        raise ValueError('Latest proven observation does not equal the requested cutoff')
    # Cross-date identity is used only to link outcomes and purge splits, not
    # to build source market/age features or to choose source listing rows.
    return dict(sorted(frames.items())), identity_map(links), guards


def listing_features(source, origin, masters):
    active = fresh_active(source, origin)
    active['asof_ask'] = pd.to_numeric(active.price, errors='coerce')
    active['asof_quantity'] = pd.to_numeric(active.quantity, errors='coerce')
    active = active.loc[active.asof_ask.gt(0) & active.asof_quantity.gt(0)].copy()
    market = active.groupby('event_id').asof_ask.agg(['median', 'size']).rename(
        columns={'median': 'market_active_median', 'size': 'market_active_count'})
    prior = source.loc[source.status.eq('sold') & source.observation_state.eq('sold_confirmed')
                       & source.sold_at_source.eq('transition_observed') & source.sold_at.lt(origin)].copy()
    prior['amount'] = pd.to_numeric(prior.price, errors='coerce')
    prior = prior.loc[prior.amount.gt(0)].groupby('event_id').amount.median()
    f = active.drop(columns=['price', 'sold_at']).join(market, on='event_id')
    f['market_sold_median'] = f.event_id.map(prior)
    f['ask_to_active_median'] = f.asof_ask / f.market_active_median
    f['ask_to_sold_median'] = f.asof_ask / f.market_sold_median
    f['days_since_listing'] = (origin - f.first_observed_at).dt.total_seconds()/86400
    f['days_until_event'] = (f.performance_at - origin).dt.total_seconds()/86400
    f['description_length'] = f.raw_description.str.len()
    f['group_slug'] = f.source_file.str.removesuffix('_master.csv')
    f['duplicate_group'] = f.raw_description.str.replace(r'\s+', '', regex=True).str.lower().map(
        lambda text: hashlib.sha1(text.encode('utf-8')).hexdigest())
    f = join_manual_features(f, masters)
    f['log_capacity'] = np.log1p(f.capacity.where(f.capacity.gt(0)))
    f['ask_to_face'] = f.asof_ask / f.base_price.where(f.base_price.gt(0))
    f['days_from_lottery'] = (origin.normalize() - f.lottery_date).dt.days
    for suffix, column in [('first', 'first_day'), ('last', 'last_day')]:
        f[f'is_{suffix}_tour_day'] = f.performance_at.dt.normalize().eq(f[column]).astype(float)
        f.loc[f[column].isna() | f.performance_at.isna(), f'is_{suffix}_tour_day'] = np.nan
    return f


def build_cases(frames, mapping, masters):
    last = max(frames)
    def physical_id(f):
        return [mapping[f'{e}|ticket:{t}'] for e, t in zip(f.event_id, f.ticket_id)]
    outcomes = first_confirmed_sales({
        at: f.assign(logical_id=physical_id(f)) for at, f in frames.items()
    })
    parts, cohorts = [], []
    for at, frame in frames.items():
        if at + WINDOW > last:
            continue
        f = listing_features(frame, at, masters)
        f['logical_id'] = physical_id(f)
        ambiguous = f.logical_id.duplicated(keep=False)
        result = f.loc[~ambiguous].merge(
            outcomes.loc[outcomes.sold_at.gt(at) & outcomes.sold_at.le(at + WINDOW)],
            on='logical_id', validate='one_to_one')
        ok = (result.asof_quantity.eq(pd.to_numeric(result.sold_quantity, errors='coerce'))
              & (result.performance_at.isna() | result.sold_at.le(result.performance_at)))
        clean = basic_clean(result.loc[ok].assign(status='sold'))
        parts.append(clean[['logical_id', 'event_id', 'duplicate_group', 'price', 'available_at',
                            *FEATURES, *MANUAL_FEATURES]].assign(origin=at))
        cohorts.append({'origin': str(at), 'valid': len(clean), 'ambiguous': int(ambiguous.sum())})
    if not parts or not any(len(part) for part in parts):
        raise ValueError('No matured, observed price cases')
    return pd.concat(parts, ignore_index=True), cohorts


def prior_rows(frame, valid, origin):
    return frame.loc[frame.origin.le(origin - WINDOW) & frame.available_at.lt(origin)
                     & ~frame.logical_id.isin(valid.logical_id)
                     & ~frame.duplicate_group.isin(valid.duplicate_group)]


def fit(frame, name):
    if frame.empty:
        raise ValueError('No historical prices for fitting')
    residual = frame.price - frame.asof_ask
    if name == 'asking_price':
        return dict(name=name)
    if name == 'shrunk_median':
        return dict(name=name, delta=float(residual.median()) * .5)
    if name not in RECIPES:
        raise ValueError(f'Unknown recipe: {name}')
    cols = list(FEATURES + MANUAL_FEATURES if name == 'residual_manual' else FEATURES)
    model = LGBMRegressor(objective='regression_l1', n_estimators=160, max_depth=3,
                          num_leaves=7, min_child_samples=25, learning_rate=.035,
                          reg_lambda=5., n_jobs=4, random_state=42, verbosity=-1)
    # Re-observing the same listing should not increase its training weight.
    weights = 1 / frame.groupby('logical_id').logical_id.transform('size')
    model.fit(frame[cols], residual, sample_weight=weights)
    return dict(name=name, cols=cols, model=model)


def predict(payload, frame):
    name = payload['name']
    delta = 0.
    if name == 'shrunk_median':
        delta = payload['delta']
    elif name != 'asking_price':
        delta = payload['model'].booster_.predict(frame[payload['cols']], num_threads=4)
    values = np.maximum(frame.asof_ask.to_numpy(float) + delta, 1.)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite price prediction')
    return values


def pick(reports):
    """One policy for all prices; keep the baseline absent a repeatable gain."""
    if len(reports) < 2:
        return RECIPES[0]
    avg = {k: np.mean([r['scores'][k]['mae_yen'] for r in reports]) for k in RECIPES}
    base = RECIPES[0]
    qualified = [k for k in RECIPES[1:] if avg[k] < .99 * avg[base] and
                 sum(r['scores'][k]['mae_yen'] < r['scores'][base]['mae_yen']
                     for r in reports) >= (len(reports)+1)//2]
    return min(qualified, key=avg.__getitem__) if qualified else base


def walk_forward(frame):
    results, predictions = [], []
    for at, valid in frame.groupby('origin', sort=True):
        train = prior_rows(frame, valid, at)
        if len(train) < 80 or len(valid) < 25 or valid.event_id.nunique() < 2:
            continue
        earlier = [r for r in results if pd.Timestamp(r['labels_observed_through']) < at
                   and pd.Timestamp(r['origin']) + WINDOW <= at]
        candidate = pick(earlier)
        scores = valid[['origin', 'logical_id', 'event_id', 'price']].copy()
        for name in RECIPES:
            scores[name] = predict(fit(train, name), valid)
        scores['walk_forward_selection'] = scores[candidate]
        results.append({'origin': str(at), 'labels_observed_through': str(valid.available_at.max()),
                        'train_rows': len(train), 'valid_rows': len(valid),
                        'events': int(valid.event_id.nunique()), 'selected_before_origin': candidate,
                        'scores': {k: metrics(valid.price, scores[k])
                                   for k in (*RECIPES, 'walk_forward_selection')}})
        predictions.append(scores)
    if len(results) < 2:
        raise ValueError('Insufficient distinct origins for comparing recipes')
    return results, pd.concat(predictions, ignore_index=True)


def run(prepared, newer, cutoff, bundle, output):
    masters, manual = load_manual(bundle)
    snapshots, groups, guards = read_history(prepared, newer, cutoff)
    spec = {'cutoff_jst': str(cutoff), 'horizon': HORIZON, 'inputs': guards,
            'manual_capture': manual['feature_capture_jst'], 'manual': manual['contract']['new'],
            'code': {str(p): digest(p) for p in [Path(__file__), MODEL_DIR / 'ask_anchored_price.py',
                                                MODEL_DIR / 'dataset.py', DECISION / 'manual_features.py',
                                                DECISION / 'snapshot_inputs.py']}}
    folder = output / fingerprint(spec)[:20]
    if folder.exists():
        report = read_json(folder / 'report.json')
        if report['contract'] != spec or any(digest(folder / k) != v for k, v in report['outputs'].items()):
            raise ValueError('Stored candidate does not match its report')
        return folder
    cases, cohorts = build_cases(snapshots, groups, masters)
    results, forecasts = walk_forward(cases)
    name = pick(results)
    eligible = cases.loc[cases.available_at.le(cutoff) & cases.origin.le(cutoff - WINDOW)]
    final = fit(eligible, name)
    if any(digest(p) != sha for p, sha in guards.items()) or load_manual(bundle)[1] != manual:
        raise ValueError('Pinned input changed while fitting')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='ask_candidate_', dir=output) as temp:
        staged = Path(temp) / 'result'
        staged.mkdir()
        final.update(training_cutoff_jst=str(cutoff), training_rows=len(eligible),
                     manual_sha256=spec['manual'], definition='7-day observed-sale posted unit price')
        save_joblib(staged / 'candidate.joblib', final)
        save_joblib(staged / 'diagnostic_predictions.joblib', forecasts)
        restored = joblib.load(staged / 'candidate.joblib')
        np.testing.assert_array_equal(predict(restored, eligible.iloc[-64:]), predict(final, eligible.iloc[-64:]))
        write_json(staged / 'report.json', {
            'status': 'retrospective_candidate_not_promoted', 'contract': spec,
            'historical_manual_availability_verified': False, 'release_selected': name,
            'cohorts': cohorts, 'folds': results, 'train_rows': len(eligible),
            'train_distinct_listing_ids': eligible.logical_id.nunique(),
            'pooled_diagnostic': {k: metrics(forecasts.price, forecasts[k])
                                  for k in (*RECIPES, 'walk_forward_selection')},
            'outputs': {name: digest(staged / name)
                        for name in ('candidate.joblib', 'diagnostic_predictions.joblib')},
        })
        staged.rename(folder)
    return folder


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('prepared', 'bundle'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--snapshot', type=Path, action='append', required=True)
    p.add_argument('--cutoff', type=pd.Timestamp, required=True, help='Proven last observation, JST')
    p.add_argument('--output', type=Path, default=MODEL_DIR / 'artifacts_v2' / 'ask_refresh')
    a = p.parse_args()
    if a.cutoff.tzinfo is not None:
        p.error('Use local JST clock without offset for --cutoff')
    print(run(a.prepared.resolve(), [s.resolve() for s in a.snapshot], a.cutoff,
              a.bundle.resolve(), a.output.resolve()))
