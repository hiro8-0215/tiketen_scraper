"""Recompute recorded holdout scores from frozen predictions and actions."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from fit_first_common import HORIZONS
from holdout_semantic_scope import read_scope
from progress import atomic_json
from stage_cache import file_hash

HERE = Path(__file__).resolve().parent
KEYS = ['origin', 'landmark_at', 'ticket_id', 'event_id', 'horizon_days']
DEMAND_P = ['p_active', 'p_sold', 'p_deleted']
ABS_TOL = 1e-9


def load_verified(scope, kind):
    report_path = scope / f'{kind}_holdout_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    suffix, key = ('actions', 'action_sha256') if kind == 'buy' else ('predictions', 'predictions_sha256')
    data = scope / f'{kind}_holdout_{suffix}.joblib'
    if report['status'] != 'diagnostic_not_promoted' or report[key] != file_hash(data):
        raise ValueError(f'{kind}: saved report or data checksum mismatch')
    return report, joblib.load(data), {p.name: file_hash(p) for p in (report_path, data)}


def require_number(actual, expected, context):
    if not np.isclose(actual, expected, rtol=1e-10, atol=ABS_TOL):
        raise ValueError(f'{context}: expected {expected!r}, recomputed {actual!r}')


def validate_forecast(frame, report, kind):
    column, probability = ('true_state', DEMAND_P) if kind == 'demand' else ('true_alternative', ['p_alternative'])
    labels = [0, 1, 2] if kind == 'demand' else [0, 1]
    if (frame.duplicated(KEYS + ['recipe']).any() or frame[KEYS].isna().any().any()
            or not frame[column].isin([-1, *labels]).all()
            or not frame.loc[~frame.horizon_complete, column].eq(-1).all()
            or not frame[probability].apply(lambda p: p.between(0, 1)).all().all()):
        raise ValueError(f'{kind}: invalid keys, labels, censoring or probabilities')
    if kind == 'demand' and not np.allclose(frame[probability].sum(axis=1), 1.0, atol=1e-7, rtol=0.0):
        raise ValueError('Demand probabilities do not sum to one')
    if set(report['score']) != set(frame.recipe):
        raise ValueError(f'{kind}: report recipes do not match predictions')
    result, first = {}, None
    for recipe, data in frame.groupby('recipe'):
        batch = data.sort_values(KEYS).reset_index(drop=True)
        same = KEYS + [column, 'horizon_complete']
        if kind == 'alternative':
            same += ['potential_savings']
        if first is None:
            first = batch[same]
        else:
            pd.testing.assert_frame_equal(first, batch[same])
        if set(batch.horizon_days) != set(HORIZONS):
            raise ValueError(f'{kind}: missing predictions for a modeled horizon')
        series_keys = [key for key in KEYS if key != 'horizon_days']
        path_columns = ['p_sold', 'p_deleted'] if kind == 'demand' else ['p_alternative']
        change = batch.groupby(series_keys, sort=False)[path_columns].diff().fillna(0)
        if (change < -ABS_TOL).any().any() or not batch.groupby(series_keys).size().eq(len(HORIZONS)).all():
            raise ValueError(f'{kind}: incomplete or nonmonotone probability path')
        result[recipe] = {}
        for h, part in batch.groupby('horizon_days'):
            score = report['score'][recipe][str(h)]
            y = part[column]
            known = y.ge(0)
            counts = {str(k): int(y.eq(k).sum()) for k in labels}
            if score['confirmed_counts'] != counts or score['unknown_rows'] != int((~known).sum()):
                raise ValueError(f'{kind}: label counts differ at {h}d')
            values = {'confirmed_counts': counts, 'unknown_rows': int((~known).sum())}
            if (kind == 'demand' and known.any()) or (kind == 'alternative' and y[known].nunique() == 2):
                raw = part.loc[known, probability].to_numpy(float)
                probability_matrix = raw if kind == 'demand' else np.hstack([1-raw, raw])
                loss = log_loss(y[known], probability_matrix, labels=labels)
                require_number(loss, score['log_loss'], f'{kind}/{recipe}/{h}d log_loss')
                values['log_loss'] = loss
                if y[known].eq(1).any() and y[known].ne(1).any():
                    values['positive_ap'] = average_precision_score(y[known].eq(1), probability_matrix[:, 1])
            elif 'log_loss' in score:
                raise ValueError(f'{kind}: scored a censored or single-class alternative horizon')
            if kind == 'demand':
                ranked = pd.concat([p.sort_values(['p_sold', 'ticket_id'], ascending=[False, True],
                                                  kind='stable').head((len(p)+9)//10)
                                    for _, p in part.groupby('landmark_at')])
                top = {'selected_rows': len(ranked), 'selected_unknown_rows': int(ranked.true_state.eq(-1).sum()),
                       'selected_observed_sold_rows': int(ranked.true_state.eq(1).sum())}
                if any(v != score['top_10_percent'][k] for k, v in top.items()):
                    raise ValueError('Demand top-decile outcomes differ from report')
                values['top_10_percent'] = top
            result[recipe][str(h)] = values
    return result


def buy_profiles():
    path = HERE.parent / 'buy_timing_model/config.py'
    spec = importlib.util.spec_from_file_location('holdout_verify_buy_config', path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config.PROFILES


def verify_buy(demand_base, alt_base, actions, report):
    outcome = demand_base[KEYS + ['true_state']].merge(
        alt_base[KEYS + ['true_alternative', 'potential_savings']], on=KEYS, validate='one_to_one'
    ).sort_values(KEYS).reset_index(drop=True)
    labels = list(outcome)
    if report['actual_purchases_observed'] is not False:
        raise ValueError('Proxy regret is not actual purchase profit')
    expected = {(origin, int(h), pairing, profile, policy)
                for origin, horizons in report['evaluation'].items()
                for h, item in horizons.items()
                for pairing, profiles in item['pairings'].items()
                for profile, methods in profiles.items()
                for policy in methods}
    action_keys = ['origin', 'horizon_days', 'pairing', 'profile', 'policy']
    if not expected or expected != set(actions[action_keys].drop_duplicates().itertuples(index=False, name=None)):
        raise ValueError('Saved action scenarios differ from the report')
    recalc = 0
    profiles = buy_profiles()
    for (pairing, profile, policy), rows in actions.groupby(['pairing', 'profile', 'policy']):
        rows = rows.sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(outcome, rows[labels])
        if not rows.action.isin(['wait', 'buy_now', 'uncertain']).all():
            raise ValueError('Unknown buying action')
        observed = rows.true_state.ge(0) & rows.true_alternative.ge(0)
        if not rows.outcome_known.eq(observed).all():
            raise ValueError('Buy evaluation included an unknown outcome')
        prof = profiles[profile]
        for (origin, h), part in rows.groupby(['origin', 'horizon_days']):
            recorded = report['evaluation'][origin][str(h)]
            observed = part.loc[part.outcome_known]
            cohort = recorded['cohort']
            if (len(part) != cohort['all_aligned'] or len(observed) != cohort['both_confirmed']
                    or len(part)-len(observed) != cohort['unknown_either']
                    or int(observed.true_alternative.eq(0).sum()) != cohort['confirmed_alternative_negative']):
                raise ValueError('Buying cohort count differs')
            method = recorded['pairings'][pairing][profile][policy]
            if observed.empty:
                if method['status'] != 'no_joint_outcomes':
                    raise ValueError('Buying at unexplained horizon without labels')
                continue
            for weight in (0., .5, 1.):
                buy = weight * observed.potential_savings
                wait = prof['sold_miss_penalty'] * (
                    observed.true_state.eq(1) + prof['deleted_multiplier']*observed.true_state.eq(2)
                ) * (1-weight*observed.true_alternative)
                measured = np.select([observed.action.eq('buy_now'), observed.action.eq('wait')],
                                     [buy, wait], default=(buy+wait)/2)
                listed = method[str(weight)]
                if listed['rows'] != len(observed) or listed['actions'] != dict(Counter(observed.action)):
                    raise ValueError('Buying action counts differ')
                require_number(measured.mean(), listed['mean_regret_yen'], 'buy mean proxy regret')
                require_number(np.median(measured), listed['median_regret_yen'], 'buy median proxy regret')
                recalc += 1
    return {'verified_scenario_scores': recalc, 'action_rows': len(actions), 'compared_keys': len(outcome)}


def run(scope):
    read_scope(scope)
    d, dp, d_hash = load_verified(scope, 'demand')
    a, ap, a_hash = load_verified(scope, 'alternative')
    b, bp, b_hash = load_verified(scope, 'buy')
    if len({(r['origin_jst'], r['target_jst']) for r in (d, a, b)}) != 1 or b['predictions'] != {
            'demand': d['predictions_sha256'], 'alternative': a['predictions_sha256']}:
        raise ValueError('The three frozen holdout stages disagree on dates or inputs')
    result = {'status': 'verified_diagnostic', 'input_hashes': {**d_hash, **a_hash, **b_hash},
              'demand': validate_forecast(dp, d, 'demand'),
              'alternative': validate_forecast(ap, a, 'alternative'),
              'buy': verify_buy(dp[dp.recipe.eq('multiclass')], ap[ap.recipe.eq('independent')], bp, b),
              'origin_jst': d['origin_jst'], 'target_jst': d['target_jst'],
              'scope': 'Recalculation verifies arithmetic and shared rows, not causal profit or model adoption.'}
    if any(file_hash(scope / name) != sha for name, sha in result['input_hashes'].items()):
        raise ValueError('Artifacts changed during verification')
    output = scope / 'holdout_verification.json'
    atomic_json(output, result)
    print(json.dumps({'output': str(output), 'buy': result['buy']}, indent=2))
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', type=Path, required=True)
    args = p.parse_args()
    run(args.scope.resolve())
