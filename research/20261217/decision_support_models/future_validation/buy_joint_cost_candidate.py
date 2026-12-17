"""An isolated buy/wait candidate estimating joint outcomes and observed offer savings."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from buy_aligned_candidate import BUY_DIR, HERE, KEYS, align, loss_bounds_action, read_predictions
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from progress import atomic_json
from stage_cache import file_hash, fingerprint

SCENARIOS = (0., .25, .5, .75, 1.)
BUY_TEST_SUCCESS = .75
MIN_CLASS_SUPPORT = 20
DEVELOPMENT_ORIGINS = {'source_6', 'source_7'}
TREE = dict(n_estimators=120, learning_rate=.04, max_depth=3, num_leaves=7,
            min_child_samples=70, reg_lambda=5., random_state=42, n_jobs=4, verbosity=-1)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def features(frame):
    columns = ['horizon_days', 'p_sold', 'p_deleted', 'p_alternative',
               'price', 'discount_ratio', 'market_price_q25']
    x = frame[columns].astype(float).copy()
    if (not np.isfinite(x).all().all() or (x.price <= 0).any() or
            not x.horizon_days.isin(HORIZONS).all()):
        raise ValueError('Invalid decision features')
    x['relative_q25'] = ((x.price - x.market_price_q25) / x.price).clip(-2, 1)
    x['log_price'] = np.log(x.price)
    return x.drop(columns=['price', 'market_price_q25'])


def fit(frame, cutoff):
    timestamps = pd.to_datetime(frame.landmark_at)
    if (timestamps.isna().any() or frame.duplicated(KEYS).any()
            or not (timestamps + pd.to_timedelta(frame.horizon_days, unit='D')).le(cutoff).all()):
        raise ValueError('Decision fitting requires distinct, matured historical keys')
    known = frame.true_state.ge(0) & frame.true_alternative.ge(0)
    fit_rows = frame.loc[known].copy()
    savings = fit_rows.potential_savings.to_numpy(float)
    if (not len(fit_rows) or not np.isfinite(savings).all() or (savings < 0).any()
            or (savings[fit_rows.true_alternative.eq(0)] != 0).any()):
        raise ValueError('Inconsistent historical savings evidence')
    y = (2 * fit_rows.true_state + fit_rows.true_alternative).astype(int)
    if set(y.unique()) != set(range(6)) or not (savings > 0).any():
        raise ValueError('Joint class support or positive savings is missing for policy fit')
    x = features(fit_rows)
    audit = {}
    for h in HORIZONS:
        h_rows = fit_rows.loc[fit_rows.horizon_days.eq(h)]
        audit[str(h)] = {'rows': len(h_rows), 'alternative_absent': int(h_rows.true_alternative.eq(0).sum()),
                         'alternative_present': int(h_rows.true_alternative.eq(1).sum()),
                         'departed': int(h_rows.true_state.ne(0).sum())}
    support = [int(h) for h, a in audit.items() if min(a['alternative_absent'],
               a['alternative_present'], a['departed']) >= MIN_CLASS_SUPPORT]
    if not support:
        raise ValueError('No horizon has adequate confirmed outcome support')
    # Each horizon is equally weighted in the pooled fits. Its internal
    # class frequencies remain unchanged.
    counts = fit_rows.horizon_days.map(fit_rows.horizon_days.value_counts())
    weights = (1. / counts).to_numpy()
    weights /= weights.mean()
    return {
        'joint': LGBMClassifier(**TREE).fit(x, y, sample_weight=weights),
        'offer_savings': LGBMRegressor(objective='poisson', **TREE).fit(
            x, savings/1000., sample_weight=weights),
        'supported_days': support, 'observed_through': str(cutoff),
        'training_rows': int(len(fit_rows)), 'cohort_by_horizon': audit,
        'joint_counts': {str(k): int(v) for k, v in y.value_counts().items()},
        'training_ids': sorted(set(zip(fit_rows.event_id, fit_rows.ticket_id))),
    }


def expected_costs(prob, savings, profile, success):
    """Joint ordering: active/absent, active/present, sold/absent, ..."""
    prob, savings = np.asarray(prob, float), np.asarray(savings, float)
    if (prob.shape != (len(savings), 6) or not np.isfinite(prob).all()
            or not np.isfinite(savings).all() or (savings < 0).any()
            or (prob < 0).any() or not np.allclose(prob.sum(axis=1), 1) or not 0 <= success <= 1):
        raise ValueError('Invalid joint cost inputs')
    p = profile['sold_miss_penalty']
    m = profile['deleted_multiplier']
    missed_without = p * (prob[:, 2] + m * prob[:, 4])
    missed_with = p * (prob[:, 3] + m * prob[:, 5])
    return success * savings, missed_without + (1 - success) * missed_with


def infer(frame, bundle):
    x = features(frame)
    prob = bundle['joint'].predict_proba(x)
    if list(bundle['joint'].classes_) != list(range(6)):
        raise ValueError('Unexpected joint class order')
    # Savings cannot exceed the original asking price.
    savings = np.clip(1000 * bundle['offer_savings'].predict(x), 0, frame.price.to_numpy(float))
    return prob, savings


def policy(frame, bundle, profile, prob, savings):
    buy, wait = expected_costs(prob, savings, profile, BUY_TEST_SUCCESS)
    supported = frame.horizon_days.isin(bundle['supported_days']).to_numpy()
    # Buying beats waiting under all success assumptions in [0, .75]
    # for the estimated costs, not necessarily for the actual outcomes.
    return np.where(supported & (buy < wait), 'buy_now', 'wait')


def local_module(name):
    spec = importlib.util.spec_from_file_location('joint_cost_' + name, BUY_DIR / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_holdout(path, kind):
    report_path = path / f'{kind}_holdout_report.json'
    report = read_json(report_path)
    pred = path / f'{kind}_holdout_predictions.joblib'
    checks = {str(p): file_hash(p) for p in (pred, report_path)}
    if (report['status'] != 'diagnostic_not_promoted'
            or checks[str(pred)] != report['predictions_sha256']):
        raise ValueError(f'Holdout {kind} predictions do not match their report')
    return joblib.load(pred), report, checks


def base_pair(d, a, context):
    fit_d, fit_a = d.loc[d.recipe.eq('multiclass')], a.loc[a.recipe.eq('independent')]
    if fit_d.empty or fit_a.empty:
        raise ValueError('The prespecified, time-available baseline predictions are required')
    return align(fit_d, fit_a, context)


def score(frame, bundle):
    decisions, preferences = local_module('decision'), local_module('config').PROFILES
    prob, savings = infer(frame, bundle)
    scopes, outputs = {}, []
    prior_ids = set(map(tuple, bundle['training_ids']))
    appears_in_fit = np.array([(eid, tid) in prior_ids for eid, tid in zip(frame.event_id, frame.ticket_id)])
    for name, profile in preferences.items():
        candidates = {'joint_cost': policy(frame, bundle, profile, prob, savings),
                      'old_robust': loss_bounds_action(frame, profile),
                      'always_wait': 'wait', 'always_buy': 'buy_now'}
        for method, actions in candidates.items():
            decisions_frame = frame.assign(action=actions, profile=name, policy=method,
                                           seen_policy_training_id=appears_in_fit)
            outputs.append(decisions_frame[KEYS + ['profile', 'policy', 'action',
                           'true_state', 'true_alternative', 'potential_savings', 'seen_policy_training_id']])
            for h, rows in decisions_frame.groupby('horizon_days'):
                item = scopes.setdefault(str(h), {}).setdefault(name, {}).setdefault(method, {})
                known = rows.true_state.ge(0) & rows.true_alternative.ge(0)
                for cohort, mask in [('all_confirmed', known),
                                     ('unseen_policy_ids_confirmed', known & ~rows.seen_policy_training_id)]:
                    valid = rows.loc[mask]
                    item[cohort] = {'rows': len(valid), 'events': int(valid.event_id.nunique()),
                        'alternative_absent': int(valid.true_alternative.eq(0).sum()),
                        'unknown_rows_in_full_horizon': int((~known).sum()),
                        'loss': {str(s): decisions.summarize(valid, profile, s)
                                 for s in SCENARIOS} if len(valid) else {}}
    return scopes, pd.concat(outputs, ignore_index=True)


def run(demand, alternative, prepared, scopes):
    d, _, guards = read_predictions(demand)
    a, _, other = read_predictions(alternative)
    guards.update(other)
    meta = prepared / 'demand_observed.joblib'
    meta_manifest = meta.with_suffix('.manifest.json')
    digest = file_hash(meta)
    if digest != read_json(meta_manifest)['frame_sha256']:
        raise ValueError('Historical context changed from its manifest')
    context = joblib.load(meta)
    cutoff = pd.Timestamp(context.attrs['observation_cutoff'])
    if not context.attrs['labels_fully_matured_only'] or pd.isna(cutoff):
        raise ValueError('Historical outcomes need a certified cutoff')
    frame = base_pair(d, a, context)
    if set(frame.origin) != DEVELOPMENT_ORIGINS:
        raise ValueError('Unexpected historical decision origins')
    guards.update({str(p): file_hash(p) for p in (
        meta, meta_manifest, Path(__file__), BUY_DIR / 'decision.py', BUY_DIR / 'config.py',
        HERE / 'buy_aligned_candidate.py')})
    if guards[str(meta)] != digest:
        raise ValueError('Historical context changed during load')

    contract = {'historical_inputs': guards, 'observed_through': str(cutoff), 'tree': TREE,
                'buy_success_guard': BUY_TEST_SUCCESS, 'min_class_support': MIN_CLASS_SUPPORT,
                'scenarios': list(SCENARIOS)}
    out = HERE / 'artifacts' / 'buy_joint_cost_candidate' / fingerprint('buy_joint_model', contract)[:20]
    model_path, manifest_path = out / 'candidate.joblib', out / 'fit.json'
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest['contract'] != contract or file_hash(model_path) != manifest['candidate_sha256']:
            raise ValueError('Saved decision candidate differs from its frozen fit manifest')
        bundle = joblib.load(model_path)
    else:
        print('Fitting joint outcomes and offer-savings proxy on October predictions', flush=True)
        bundle = fit(frame, cutoff)
        if any(file_hash(p) != v for p, v in guards.items()):
            raise ValueError('Historical fit input changed')
        out.mkdir(parents=True, exist_ok=True)
        atomic_joblib(bundle, model_path)
        atomic_json(manifest_path, {'status': 'frozen_diagnostic', 'contract': contract,
                    'candidate_sha256': file_hash(model_path), 'training_rows': bundle['training_rows'],
                    'cohort_by_horizon': bundle['cohort_by_horizon'], 'joint_counts': bundle['joint_counts'],
                    'supported_days': bundle['supported_days']})

    # Load holdout outcomes only after the candidate has been frozen.
    for scope in scopes:
        dh, dr, dguards = validate_holdout(scope, 'demand')
        ah, ar, aguards = validate_holdout(scope, 'alternative')
        if ((dr['origin_jst'], dr['target_jst']) != (ar['origin_jst'], ar['target_jst'])
                or not cutoff < pd.Timestamp(dr['origin_jst'])):
            raise ValueError('Holdout periods disagree or overlap policy-label cutoff')
        if not pd.to_datetime(dh.landmark_at).eq(pd.Timestamp(dr['origin_jst'])).all():
            raise ValueError('Holdout origins disagree with row timestamps')
        context = dh.loc[dh.recipe.eq('multiclass') & dh.horizon_days.eq(min(HORIZONS))]
        paired = base_pair(dh, ah, context)
        evaluation_dir = out / 'evaluations' / fingerprint('joint_policy_holdout', {**dguards, **aguards})[:20]
        print(f'Evaluating {dr["origin_jst"]} -> {dr["target_jst"]}', flush=True)
        scores, actions = score(paired, bundle)
        guard_all = {**guards, **dguards, **aguards, str(model_path): read_json(manifest_path)['candidate_sha256']}
        if any(file_hash(p) != v for p, v in guard_all.items()):
            raise ValueError('A frozen input changed during evaluation')
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        action_path = evaluation_dir / 'actions.joblib'
        report_path = evaluation_dir / 'report.json'
        atomic_joblib(actions, action_path)
        atomic_json(report_path, {'status': 'diagnostic_not_promoted', 'candidate_fit': str(manifest_path),
            'scope': str(scope), 'origin_jst': dr['origin_jst'], 'target_jst': dr['target_jst'],
            'predictions': {**dguards, **aguards}, 'action_sha256': file_hash(action_path),
            'actual_purchase_execution_observed': False, 'evaluation': scores})
        print(report_path, flush=True)
    return manifest_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('demand', 'alternative', 'prepared'):
        parser.add_argument('--' + option, required=True, type=Path)
    parser.add_argument('--scope', required=True, type=Path, action='append')
    args = parser.parse_args()
    print(run(args.demand.resolve(), args.alternative.resolve(), args.prepared.resolve(),
              [p.resolve() for p in args.scope]))
