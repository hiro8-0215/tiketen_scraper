"""Cost-sensitive immediate-buy candidate using only frozen first-offer evidence."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

from buy_aligned_candidate import read_predictions
from buy_joint_cost_candidate import (HERE, KEYS, SCENARIOS, TREE, base_pair, features,
                                      local_module, read_json, validate_holdout)
from evaluate_frozen_holdout import DECISION
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from market_anchored_offer_policy import stable
from progress import atomic_json
from stage_cache import file_hash, fingerprint
from train_first_offer_policy import LABELS, supervised_target

FIT_ORIGIN, VALID_ORIGIN = 'source_6', 'source_7'
SELECTION_SCENARIOS = (.5, .75)
THRESHOLDS = (.5, .6, .7, .8, .9)
SETTINGS = {**TREE, 'n_estimators': 90, 'min_child_samples': 40}


def known_outcomes(frame):
    return frame.true_state.ge(0) & frame.true_alternative.ge(0)


def buy_advantage(frame, profile, success):
    """Signed opportunity-loss reduction from buying rather than waiting."""
    if (not known_outcomes(frame).all() or not np.isfinite(frame.potential_savings).all()
            or (frame.potential_savings < 0).any() or not 0 <= success <= 1):
        raise ValueError('Advantage requires both observed results and a valid fixed scenario')
    penalty = profile['sold_miss_penalty']
    lost = penalty*(frame.true_state.eq(1) + profile['deleted_multiplier']*frame.true_state.eq(2))
    return (lost*(1-success*frame.true_alternative)-success*frame.potential_savings).to_numpy(float)


def historical_split(frame, context, cutoff):
    names = ['event_id', 'ticket_id', 'landmark_at']
    rows = frame.merge(context[names+['duplicate_group']], on=names,
                       validate='many_to_one', how='left')
    if (rows.duplicate_group.isna().any() or set(rows.origin) != {FIT_ORIGIN, VALID_ORIGIN}
            or rows.duplicated(KEYS).any()
            or not (rows.landmark_at+pd.to_timedelta(rows.horizon_days, unit='D')).le(cutoff).all()):
        raise ValueError('Historical policy split has missing groups or immature outcomes')
    earlier, later = [rows.loc[rows.origin.eq(x)] for x in (FIT_ORIGIN, VALID_ORIGIN)]
    if earlier.landmark_at.max() >= later.landmark_at.min():
        raise ValueError('Historical policy origins not ordered')
    # Exclude the entire later prediction cohort, not only the observed part.
    overlap = earlier.ticket_id.isin(later.ticket_id) | earlier.duplicate_group.isin(later.duplicate_group)
    return earlier.loc[~overlap & known_outcomes(earlier)], later.loc[known_outcomes(later)], int(overlap.sum())


def choose_gate(frame, raw, profile):
    if not raw.index.equals(frame.index) or not raw.between(-1, 1).all():
        raise ValueError('Candidate scores do not correspond to the historical calibration cohort')
    outcomes = {s: buy_advantage(frame, profile, s) for s in SELECTION_SCENARIOS}
    evidence, admissible = {}, []
    for cut in THRESHOLDS:
        buy = raw.ge(cut).to_numpy()
        stats = {str(s): {'sum_advantage_yen': float(delta[buy].sum()),
                         'benefit_events': int(frame.loc[buy & (delta > 0), 'event_id'].nunique())}
                 for s, delta in outcomes.items()}
        evidence[str(cut)] = {'buys': int(buy.sum()), 'by_scenario': stats}
        if all(item['sum_advantage_yen'] > 0 and item['benefit_events'] >= 2 for item in stats.values()):
            admissible.append((min(item['sum_advantage_yen'] for item in stats.values()), cut))
    return max(admissible)[1] if admissible else None, evidence


def fit_policy(training, development, profile):
    delta = buy_advantage(training, profile, max(SELECTION_SCENARIOS))
    nonzero = delta != 0
    x, y = features(training.loc[nonzero]), (delta[nonzero] > 0).astype(int)
    if set(y) != {0, 1} or development.empty:
        raise ValueError('Insufficient historical buy / wait classes')
    # Weighted logistic loss: scores rank weighted proxy advantage, not
    # an unweighted probability of being cheaper or completing a purchase.
    weights = np.abs(delta[nonzero])
    fit = LGBMClassifier(**SETTINGS).fit(x, y, sample_weight=weights/weights.mean())
    domain = [float(training.price.min()), float(training.price.max())]
    score = predict_score(development, fit, domain)
    gate, evidence = choose_gate(development, score, profile)
    return {'model': fit, 'threshold': gate, 'price_domain': domain,
            'fitting_rows': len(training), 'untied_rows': len(x), 'fitting_positive': int(y.sum()),
            'development_rows': len(development), 'development_positive': int(
                (buy_advantage(development, profile, max(SELECTION_SCENARIOS)) > 0).sum()),
            'development_grid': evidence}


def predict_score(frame, model, domain):
    if list(model.classes_) != [0, 1]:
        raise ValueError('Unexpected advantage classifier output')
    score = model.predict_proba(features(frame))[:, 1]
    return pd.Series(score, index=frame.index).where(frame.price.between(*domain), -1.)


def evaluate(frame, bundle):
    profiles = local_module('config').PROFILES
    summarize = local_module('decision').summarize
    known = known_outcomes(frame)
    stats, actions = {}, []
    for name, profile in profiles.items():
        recipe = bundle[name]
        score = predict_score(frame, recipe['model'], recipe['price_domain'])
        gate = recipe['threshold']
        decision = score.ge(gate) if gate is not None else pd.Series(False, index=score.index)
        for method, buy in [('selected', decision), ('unfiltered_half_diagnostic', score.ge(.5)),
                            ('always_wait', pd.Series(False, index=score.index))]:
            acted = frame[KEYS+LABELS].assign(action=np.where(buy, 'buy_now', 'wait'),
                                           profile=name, method=method, weighted_score=score.where(score.ge(0)))
            actions.append(acted)
            for h, valid in acted.loc[known].groupby('horizon_days'):
                result = stats.setdefault(str(h), {}).setdefault(name, {}).setdefault(method, {})
                result['loss'] = {str(s): summarize(valid, profile, s) for s in SCENARIOS}
                result['advantage'] = {}
                for s in SELECTION_SCENARIOS:
                    savings = buy_advantage(valid, profile, s)
                    buy = valid.action.eq('buy_now').to_numpy()
                    result['advantage'][str(s)] = {
                        'actual_buy_favorable': int((savings > 0).sum()),
                        'buy_favorable_captured': int((buy & (savings > 0)).sum()),
                        'buy_harmful': int((buy & (savings < 0)).sum()),
                        'buy_neutral': int((buy & (savings == 0)).sum()),
                        'unweighted_ap': float(average_precision_score(
                            savings > 0, score.loc[valid.index])) if (savings > 0).any() else None}
    return stats, pd.concat(actions, ignore_index=True)


def run(first_fit, demand, alternative, prepared, replays):
    fit_path = first_fit / 'fit.json'
    timing_path = first_fit / 'timing.joblib'
    old = read_json(fit_path)
    d, _, dh = read_predictions(demand)
    a, _, ah = read_predictions(alternative)
    meta = prepared / 'demand_observed.joblib'
    guards = {**dh, **ah, str(meta): file_hash(meta)}
    if any(old['contract']['inputs'].get(k) != digest for k, digest in guards.items()):
        raise ValueError('Historical forecasts differ from the first-offer training receipt')
    guards.update({str(timing_path): old['hashes']['timing'], str(fit_path): file_hash(fit_path)})
    stable(guards)
    code = [Path(__file__), HERE / 'buy_joint_cost_candidate.py', HERE / 'buy_aligned_candidate.py',
            HERE / 'train_first_offer_policy.py', HERE / 'market_anchored_offer_policy.py',
            DECISION / 'buy_timing_model/decision.py',
            DECISION / 'buy_timing_model/config.py']
    guards.update({str(p): file_hash(p) for p in code})
    context = joblib.load(meta)
    historical = supervised_target(base_pair(d, a, context).reset_index(drop=True), joblib.load(timing_path))
    cutoff = pd.Timestamp(old['contract']['cutoff'])
    earlier, later, purged = historical_split(historical, context, cutoff)
    print(f'Historical matched pairs: fitting={len(earlier):,}, threshold check={len(later):,}', flush=True)
    profiles = local_module('config').PROFILES
    contract = {'inputs': guards, 'cutoff': str(cutoff), 'settings': SETTINGS,
                'assumptions': list(SELECTION_SCENARIOS), 'thresholds': list(THRESHOLDS)}
    out = HERE / 'artifacts' / 'direct_buy_advantage' / fingerprint('direct_buy_advantage', contract)[:20]
    model_path = out / 'candidate.joblib'
    record_path = out / 'fit.json'
    if record_path.exists():
        saved = read_json(record_path)
        if saved['contract'] != contract or file_hash(model_path) != saved['candidate_sha256']:
            raise ValueError('Frozen direct buy candidate changed')
        models = joblib.load(model_path)
    else:
        models = {name: fit_policy(earlier, later, profile) for name, profile in profiles.items()}
        stable(guards)
        out.mkdir(parents=True, exist_ok=True)
        atomic_joblib(models, model_path)
        atomic_json(record_path, {'contract': contract, 'purged_overlapping_rows_including_unknown': purged,
                    'candidate_sha256': file_hash(model_path),
                    'profiles': {k: {n: v for n, v in value.items() if n != 'model'}
                                 for k, value in models.items()},
                    'development_limitations': 'Early and late origins separate and purged, both labeled through the '
                                               'same November 4 snapshot; no claim of Oct 27 live deployment.'})
    # Evaluation outcomes are read only after the selected policy is frozen.
    for replay in replays:
        receipt = replay / 'report.json'
        digest = file_hash(receipt)
        certified = read_json(receipt)
        inputs = certified['contract']['inputs']
        scope, = {Path(k).parent for k in inputs if Path(k).name == 'holdout_verification.json'}
        d, dr, dg = validate_holdout(scope, 'demand')
        a, ar, ag = validate_holdout(scope, 'alternative')
        date = dr['origin_jst'], dr['target_jst']
        if (date != (ar['origin_jst'], ar['target_jst'])
                or date != (certified['contract']['origin_jst'], certified['contract']['target_jst'])
                or pd.Timestamp(date[0]) <= cutoff or certified['status'] != 'diagnostic_not_promoted'
                or any(inputs.get(k) != v for k, v in {**dg, **ag}.items())):
            raise ValueError('Forecasts do not match the pre-existing chronological replay')
        timing = replay / 'outcomes.joblib'
        proof = {**dg, **ag, str(timing): certified['outcomes_sha256'], str(receipt): digest}
        stable(proof)
        labels = joblib.load(timing)
        pred = base_pair(d, a, d.loc[d.recipe.eq('multiclass') & d.horizon_days.eq(min(HORIZONS))]).reset_index(drop=True)
        pd.testing.assert_frame_equal(pred[KEYS+['true_state']].sort_values(KEYS).reset_index(drop=True),
                                      labels[KEYS+['true_state']].sort_values(KEYS).reset_index(drop=True))
        result, actions = evaluate(supervised_target(pred, labels), models)
        stable(proof)
        dest = out / 'evaluation' / replay.name
        dest.mkdir(parents=True, exist_ok=True)
        atomic_joblib(actions, dest / 'actions.joblib')
        atomic_json(dest / 'report.json', {'status': 'diagnostic_not_promoted', 'fit': str(record_path),
                    'origin': date[0], 'target': date[1], 'input_sha256': proof, 'horizons': result,
                    'actual_purchases_observed': False, 'actions_sha256': file_hash(dest/'actions.joblib')})
        print(dest / 'report.json', flush=True)
    return record_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('first-fit', 'demand', 'alternative', 'prepared'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--replay', required=True, action='append', type=Path)
    args = parser.parse_args()
    print(run(args.first_fit.resolve(), args.demand.resolve(), args.alternative.resolve(),
              args.prepared.resolve(), [p.resolve() for p in args.replay]))
