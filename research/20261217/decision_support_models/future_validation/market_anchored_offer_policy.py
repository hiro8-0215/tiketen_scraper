"""Compare a local market-anchored first-offer rule on frozen chronological cohorts."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from buy_aligned_candidate import read_predictions
from buy_joint_cost_candidate import (HERE, KEYS, SCENARIOS, TREE, base_pair, features, infer,
                                      local_module, policy, read_json, validate_holdout)
from evaluate_frozen_holdout import DECISION
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from progress import atomic_json
from stage_cache import file_hash, fingerprint
from train_first_offer_policy import LABELS, supervised_target

# One predeclared small model; settings and action rule never use November outcomes.
RESIDUAL_TREE = {**TREE, 'n_estimators': 90, 'objective': 'huber', 'alpha': .9}


def market(f):
    price, q25, probability = [f[c].to_numpy(float) for c in ('price', 'market_price_q25', 'p_alternative')]
    if (not np.isfinite([price, q25, probability]).all() or (price <= 0).any() or (q25 <= 0).any()
            or ((probability < 0) | (probability > 1)).any()):
        raise ValueError('Market anchor requires valid source-time prices and probabilities')
    return probability * np.maximum(0., price-q25), np.maximum(2000., np.minimum(price, q25))


def fit_residual(training, cutoff):
    times = pd.to_datetime(training.landmark_at)
    if (times.isna().any() or training.duplicated(KEYS).any()
            or not (times + pd.to_timedelta(training.horizon_days, unit='D')).le(cutoff).all()):
        raise ValueError('Historical residual targets must be unique and mature')
    known = training.true_state.ge(0) & training.true_alternative.ge(0)
    selected = training.loc[known]
    expected, scale = market(selected)
    y = selected.potential_savings.to_numpy(float)
    if (not len(y) or not np.isfinite(y).all() or (y < 0).any() or (y > selected.price).any()
            or (y[selected.true_alternative.eq(0)] != 0).any()):
        raise ValueError('Invalid historical first-offer targets')
    weights = (1 / selected.horizon_days.map(selected.horizon_days.value_counts())).to_numpy(float)
    weights /= weights.mean()
    residual = (y-expected)/scale
    return {
        'estimator': LGBMRegressor(**RESIDUAL_TREE).fit(features(selected), residual, sample_weight=weights),
        'price_domain': [float(selected.price.min()), float(selected.price.max())],
        'rows': len(selected),
        'cutoff': str(cutoff),
        'target': 'first_offer_market_residual',
    }


def predict(frame, artifact):
    anchor, scale = market(frame)
    outside = ~frame.price.between(*artifact['price_domain']).to_numpy()
    correction = np.zeros(len(frame))
    if not outside.all():
        correction[~outside] = artifact['estimator'].predict(features(frame.loc[~outside])) * scale[~outside]
    adjusted = np.clip(anchor+correction, 0, frame.price.to_numpy(float))
    return anchor, adjusted, outside


def score(frame, first, direct, residual):
    probability, direct_savings = infer(frame, direct)
    anchor, adjusted, outside = predict(frame, residual)
    estimates = {'first_direct': direct_savings, 'market_only': anchor, 'market_residual': adjusted}
    scored = first[KEYS + LABELS].assign(source_price=frame.price, outside_training_price_domain=outside,
                                       **{k+'_yen': v for k, v in estimates.items()})
    profiles = local_module('config').PROFILES
    summarize = local_module('decision').summarize
    known = scored.true_state.ge(0) & scored.true_alternative.ge(0)
    summaries, actions = {}, []
    for h in HORIZONS:
        horizon = scored.horizon_days.eq(h)
        eval_rows = horizon & known
        item = summaries[str(h)] = {'aligned': int(horizon.sum()), 'both_known': int(eval_rows.sum()),
                                    'outside_price_domain': int((horizon & outside).sum()),
                                    'outside_confirmed': int((eval_rows & outside).sum()),
                                    'regression': {}, 'profiles': {}}
        for cohort, subset in [('all_confirmed', eval_rows), ('inside_confirmed', eval_rows & ~outside)]:
            item['regression'][cohort] = {}
            if subset.any():
                for name, savings in estimates.items():
                    error = savings[subset] - scored.loc[subset, 'potential_savings'].to_numpy()
                    item['regression'][cohort][name] = {'rows': len(error), 'mae_yen': float(np.abs(error).mean()),
                            'rmse_yen': float(np.sqrt(np.mean(error**2))), 'bias_yen': float(error.mean())}
    for name, profile in profiles.items():
        decisions = {kind: policy(frame, direct, profile, probability, value)
                     for kind, value in estimates.items()}
        for method, action in {**decisions, 'always_wait': 'wait'}.items():
            acted = scored[KEYS + LABELS].assign(profile=name, recipe=method, action=action)
            actions.append(acted)
            for h, rows in acted.loc[known].groupby('horizon_days'):
                summaries[str(h)]['profiles'].setdefault(name, {})[method] = {
                    str(r): summarize(rows, profile, r) for r in SCENARIOS}
    return summaries, scored, pd.concat(actions, ignore_index=True)


def stable(paths):
    if any(file_hash(p) != digest for p, digest in paths.items()):
        raise ValueError('A frozen input changed')


def run(first_fit, demand, alternative, prepared, replays):
    source = first_fit / 'fit.json'
    fit_sha = file_hash(source)
    existing = read_json(source)
    inputs = existing['contract']['inputs']
    if existing['contract']['learning_target'] != 'first_vs_hindsight':
        raise ValueError('Expected the frozen first-offer supervision artifacts')
    packed = {first_fit / f'{k}.joblib': existing['hashes'][k] for k in ('timing', 'first_trained')}
    stable(packed)
    direct = joblib.load(first_fit / 'first_trained.joblib')
    d, _, dh = read_predictions(demand)
    a, _, ah = read_predictions(alternative)
    context = prepared / 'demand_observed.joblib'
    dependencies = {**dh, **ah, str(context): file_hash(context)}
    if any(inputs.get(key) != value for key, value in dependencies.items()):
        raise ValueError('The training data is not the same as the first-offer fit')
    guards = {**dependencies, **{str(p): digest for p, digest in packed.items()}, str(source): fit_sha}
    code = [Path(__file__), HERE / 'buy_joint_cost_candidate.py', HERE / 'buy_aligned_candidate.py',
            HERE / 'train_first_offer_policy.py', DECISION / 'buy_timing_model/config.py',
            DECISION / 'buy_timing_model/decision.py']
    guards.update({str(p): file_hash(p) for p in code})
    historical = base_pair(d, a, joblib.load(context)).reset_index(drop=True)
    cutoff = pd.Timestamp(existing['contract']['cutoff'])
    first = supervised_target(historical, joblib.load(first_fit / 'timing.joblib'))
    contract = {'inputs': guards, 'tree': RESIDUAL_TREE, 'fit_observed_through_jst': str(cutoff)}
    out = HERE / 'artifacts' / 'market_anchored_offer_policy' / fingerprint('market_anchored_offer_policy', contract)[:20]
    artifact_path, fit_path = out / 'candidate.joblib', out / 'fit.json'
    if fit_path.is_file():
        prior = read_json(fit_path)
        if prior['contract'] != contract or file_hash(artifact_path) != prior['candidate_sha256']:
            raise ValueError('Frozen residual model changed')
        model = joblib.load(artifact_path)
    else:
        model = fit_residual(first, cutoff)
        if model['rows'] != existing['rows'] or model['cutoff'] != direct['observed_through']:
            raise ValueError('Residual and direct fits disagree on historical data')
        stable(guards)
        out.mkdir(parents=True, exist_ok=True)
        atomic_joblib(model, artifact_path)
        atomic_json(fit_path, {'contract': contract, 'candidate_sha256': file_hash(artifact_path),
                              'price_domain': model['price_domain'], 'training_rows': model['rows']})
    for replay in replays:
        report_path = replay / 'report.json'
        sha = file_hash(report_path)
        receipt = read_json(report_path)
        inputs = receipt['contract']['inputs']
        scope, = {Path(k).parent for k in inputs if Path(k).name == 'holdout_verification.json'}
        d, dr, dh = validate_holdout(scope, 'demand')
        a, ar, ah = validate_holdout(scope, 'alternative')
        dates = (dr['origin_jst'], dr['target_jst'])
        if (receipt['status'] != 'diagnostic_not_promoted' or cutoff >= pd.Timestamp(dates[0])
                or dates != (ar['origin_jst'], ar['target_jst'])
                or dates != (receipt['contract']['origin_jst'], receipt['contract']['target_jst'])
                or any(inputs.get(key) != digest for key, digest in {**dh, **ah}.items())):
            raise ValueError('Holdout time window or frozen source does not match first-offer evidence')
        path = replay / 'outcomes.joblib'
        proof = {**dh, **ah, str(path): receipt['outcomes_sha256'], str(report_path): sha}
        stable(proof)
        timing = joblib.load(path)
        frame = base_pair(d, a, d.loc[d.recipe.eq('multiclass') & d.horizon_days.eq(min(HORIZONS))]).reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[KEYS+['true_state']].sort_values(KEYS).reset_index(drop=True),
                                      timing[KEYS+['true_state']].sort_values(KEYS).reset_index(drop=True))
        first = supervised_target(frame, timing)
        evaluations, estimates, actions = score(frame, first, direct, model)
        stable(proof)
        dest = out / 'evaluation' / replay.name
        dest.mkdir(parents=True, exist_ok=True)
        outputs = {'predictions': estimates, 'actions': actions}
        for key, value in outputs.items():
            atomic_joblib(value, dest / f'{key}.joblib')
        atomic_json(dest / 'report.json', {'status': 'diagnostic_not_promoted', 'origin_jst': dates[0],
                  'target_jst': dates[1], 'fit': str(fit_path), 'holdout_inputs': proof,
                  'outputs': {k: file_hash(dest / f'{k}.joblib') for k in outputs}, 'horizons': evaluations,
                  'actual_purchases_observed': False, 'price_domain_excluded_from_scores': False})
        print(dest / 'report.json')
    return fit_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('first-fit', 'demand', 'alternative', 'prepared'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--replay', required=True, action='append', type=Path)
    args = parser.parse_args()
    print(run(args.first_fit.resolve(), args.demand.resolve(), args.alternative.resolve(),
              args.prepared.resolve(), [p.resolve() for p in args.replay]))
