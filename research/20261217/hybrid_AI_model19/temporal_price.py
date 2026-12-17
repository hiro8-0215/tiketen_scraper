"""Development reference-price bridge: known-before-origin fit for every listing."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

from registration import ROOT, read_registration, sha

AVERAGE = ('days_since_listing', 'days_until_event', 'asof_quantity', 'description_length')
MARKET = ('market_sold_median', 'market_active_count')
MASTER = ('base_price', 'log_capacity', 'total_stages', 'days_from_lottery',
          'is_first_tour_day', 'is_last_tour_day')
SCHEMA = {'static': AVERAGE, 'past_market': AVERAGE + MARKET,
          'market_manual_replay': AVERAGE + MARKET + MASTER}


def choose_prior(cases, active, origin):
    from ask_refresh import WINDOW
    return cases.loc[cases.origin.le(origin-WINDOW) & cases.available_at.lt(origin)
                     & ~cases.logical_id.isin(active.physical_id)
                     & ~cases.duplicate_group.isin(active.duplicate_group)].copy()


def fit(prior, recipe):
    if recipe not in SCHEMA or prior.empty:
        raise ValueError('No certified earlier sales or unknown reference price recipe')
    x = prior[list(SCHEMA[recipe])]
    model = LGBMRegressor(objective='regression_l1', n_estimators=180, max_depth=4,
                          num_leaves=12, min_child_samples=40, learning_rate=.035,
                          reg_lambda=5., n_jobs=4, random_state=42, verbosity=-1)
    weights = 1 / prior.groupby('logical_id').logical_id.transform('size')
    model.fit(x, np.log1p(prior.price), sample_weight=weights)
    return model


def predict(model, active, recipe):
    y = np.expm1(model.booster_.predict(active[list(SCHEMA[recipe])], num_threads=4))
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Reference model returned a bad positive unit price')
    return y


def scores(rows, columns):
    y = rows.price.to_numpy()
    if len(y) == 0:
        return {}
    meta = {'rows': len(y), 'events': rows.event_id.nunique()}
    for name in columns:
        p = rows[name].to_numpy()
        if not np.isfinite(p).all():
            raise ValueError('A comparator is absent for a scored row')
        def by_price(mask):
            if not mask.any():
                return None
            return {'n': int(mask.sum()), 'mae_yen': mean_absolute_error(y[mask], p[mask]),
                    'mape_pct': 100*mean_absolute_percentage_error(y[mask], p[mask]),
                    'mean_error_yen': float(np.mean(p[mask]-y[mask]))}
        meta[name] = {'all': by_price(np.ones(len(y), dtype=bool)), 'at_most_5000': by_price(y <= 5000),
                      'at_least_50000': by_price(y >= 50000)}
    return meta


def compare(frames, identity, cases, manual):
    from ask_refresh import listing_features
    estimates, score_rows, audit = [], [], []
    for origin, snapshot in frames.items():
        active = listing_features(snapshot, origin, manual)
        active['physical_id'] = [identity[f'{e}|ticket:{t}'] for e,t in zip(active.event_id, active.ticket_id)]
        prior = choose_prior(cases, active, origin)
        if len(prior) < 80:
            print(f'{origin}: unavailable bridge ({len(prior)} safe prior sales)', flush=True)
            continue
        prior_median = float(prior.price.median())
        result = active[['ticket_id','event_id','physical_id']].assign(origin=origin)
        result['prior_event_median'] = active.market_sold_median.fillna(prior_median).to_numpy()
        for r in SCHEMA:
            result[r] = predict(fit(prior, r), active, r)
        output_cols = ['prior_event_median', *SCHEMA]
        eval_ = (result.loc[~result.physical_id.duplicated(keep=False)]
                 .merge(cases.loc[cases.origin.eq(origin), ['logical_id','price']],
                        left_on='physical_id', right_on='logical_id', validate='one_to_one'))
        audit.append({'origin_jst': str(origin), 'train_rows': len(prior), 'prediction_rows': len(result),
                      'max_training_label_observed_jst': str(prior.available_at.max()),
                      'score': scores(eval_, output_cols)})
        estimates.append(result)
        score_rows.append(eval_)
        print(f'{origin}: train {len(prior):,}, predictions {len(result):,}, confirmed sales {len(eval_):,}', flush=True)
    if not estimates:
        raise ValueError('No temporally disjoint reference price estimates')
    return audit, pd.concat(estimates, ignore_index=True), pd.concat(score_rows, ignore_index=True)


def run(prepared, bundle, snapshots, cutoff, output):
    sys.path.insert(0, str(ROOT/'hybrid_AI_model18'))
    from ask_refresh import build_cases, read_history, load_manual
    from provenance import fingerprint, read_json, save_joblib, write_json
    registration = read_registration()
    master, master_meta = load_manual(bundle)
    frames, identity, guards = read_history(prepared, snapshots, cutoff)
    code = [Path(__file__), ROOT/'hybrid_AI_model18/ask_refresh.py',
            ROOT/'decision_support_models/future_validation/snapshot_inputs.py',
            ROOT/'decision_support_models/future_validation/manual_features.py']
    spec = {'inputs': guards, 'criteria': registration['inputs']['protocol_sha256'],
            'cutoff_jst': str(cutoff), 'manual_capture': master_meta['feature_capture_jst'],
            'manual': master_meta['contract']['new'], 'code': {str(p): sha(p) for p in code}}
    destination = output / fingerprint(spec)[:20]
    if destination.exists():
        report = read_json(destination/'report.json')
        if report['contract'] != spec or any(sha(destination/k)!=v for k,v in report['outputs'].items()):
            raise ValueError('Reference candidate has changed')
        return destination
    cases, _ = build_cases(frames, identity, master)
    audit, estimates, evaluation = compare(frames, identity, cases, master)
    candidates = {r: fit(cases.loc[cases.available_at.le(cutoff)], r) for r in SCHEMA}
    if any(sha(Path(k)) != h for k, h in {**guards, **spec['code']}.items()):
        raise ValueError('Reference bridge inputs changed during training')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='ref_bridge_', dir=output) as tmp:
        target = Path(tmp)/'result'
        target.mkdir()
        save_joblib(target/'candidates.joblib', {'recipes': candidates, 'feature_schema': SCHEMA,
                                                 'training_cutoff': str(cutoff)})
        save_joblib(target/'temporal_forecasts.joblib', estimates)
        save_joblib(target/'diagnostic_sales.joblib', evaluation)
        restored = joblib.load(target/'candidates.joblib')
        for r, model in candidates.items():
            np.testing.assert_array_equal(predict(restored['recipes'][r], cases.iloc[:20], r),
                                          predict(model, cases.iloc[:20], r))
        write_json(target/'report.json', {
            'status': 'development_only', 'contract': spec, 'folds': audit,
            'known_sale_unit_price_only': True, 'used_as_sole_final_score': False,
            'new_manual_historical_availability_verified': False,
            'pooled': scores(evaluation, ['prior_event_median', *SCHEMA]),
            'outputs': {p.name: sha(p) for p in target.iterdir()},
        })
        target.rename(destination)
    return destination


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'bundle', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--snapshot', type=Path, action='append', required=True)
    p.add_argument('--cutoff', type=pd.Timestamp, required=True)
    a = p.parse_args()
    print(run(a.prepared.resolve(), a.bundle.resolve(), [f.resolve() for f in a.snapshot], a.cutoff, a.output.resolve()))
