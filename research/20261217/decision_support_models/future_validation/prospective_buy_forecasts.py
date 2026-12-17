"""Seal buy/wait actions from the already sealed origin forecasts, without outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from buy_joint_cost_candidate import KEYS, base_pair, infer, local_module, policy
from direct_buy_advantage import predict_score
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from frozen_candidate_round import BUY_MODELS, check_hashes, open_contract
from market_anchored_offer_policy import predict
from progress import atomic_json
from stage_cache import file_hash
from verify_prospective_forecasts import read_origin

ACTION_KEYS = [*KEYS, 'profile', 'policy']
OUTPUT = 'buy_origin_actions.joblib'
RECEIPT = 'buy_origin_report.json'


def align_origin(demand, alternative):
    # The existing aligner requires label columns; these are exclusively unknown
    # sentinels and are discarded before any policy is called.
    d = demand.assign(origin='heldout_november', true_state=-1)
    a = alternative.assign(origin='heldout_november', true_alternative=-1, potential_savings=np.nan)
    meta = d.loc[d.recipe.eq('multiclass') & d.horizon_days.eq(min(HORIZONS))]
    pair = base_pair(d, a, meta).drop(columns=['true_state', 'true_alternative', 'potential_savings'])
    return pair.reset_index(drop=True)


def make_actions(pair, models, profiles):
    joint, first_savings = infer(pair, models['first_offer'])
    anchor, adjusted, _ = predict(pair, models['market_residual'])
    estimates = {'first_direct': first_savings, 'market_only': anchor, 'market_residual': adjusted}
    parts = []
    for name, profile in profiles.items():
        offered = {method: policy(pair, models['first_offer'], profile, joint, value)
                   for method, value in estimates.items()}
        direct = models['direct_buy'][name]
        weighted = predict_score(pair, direct['model'], direct['price_domain'])
        gate = direct['threshold']
        buy = weighted.ge(gate) if gate is not None else np.zeros(len(pair), dtype=bool)
        for method, action in {**offered, 'direct_buy': np.where(buy, 'buy_now', 'wait'),
                               'always_wait': 'wait'}.items():
            parts.append(pair[KEYS].assign(profile=name, policy=method, action=action))
    result = pd.concat(parts, ignore_index=True)
    validate_actions(result)
    return result


def validate_actions(result):
    if (set(result.columns) != set(ACTION_KEYS + ['action'])
            or result.empty or result[ACTION_KEYS].isna().any().any()
            or result.duplicated(ACTION_KEYS).any()
            or set(result.horizon_days) != set(HORIZONS)
            or not result.action.isin(['buy_now', 'wait']).all()
            or not result.loc[result.policy.eq('always_wait'), 'action'].eq('wait').all()):
        raise ValueError('Invalid or outcome-dependent prospective action file')


def run(scope, contract_path):
    fixed = open_contract(contract_path)
    frames, audit, registration = read_origin(scope, contract_path)
    if audit['pending']:
        raise ValueError('Both source-only forecasts are required')
    receipt_at = pd.Timestamp.now(tz='UTC')
    origin = pd.Timestamp(audit['origin_jst'], tz='Asia/Tokyo')
    if not pd.Timestamp(registration['registered_at_utc']) <= receipt_at < origin + pd.Timedelta(days=min(HORIZONS)):
        raise ValueError('The first horizon must not have matured')
    action_path, report_path = scope / OUTPUT, scope / RECEIPT
    if action_path.exists() or report_path.exists():
        raise FileExistsError('Do not overwrite the sealed buy actions')
    guard = {str(path): fixed['components']['buy'][name] for name, path in BUY_MODELS.items()}
    guard.update({str(scope / f'{k}_origin_predictions.joblib'): value['sha256']
                  for k, value in audit['checks'].items()})
    for path in (contract_path, contract_path.with_name('origin.json'), scope / 'scope.json',
                 Path(__file__)):
        guard[str(path)] = file_hash(path)
    check_hashes(guard)
    pair = align_origin(frames['demand'], frames['alternative'])
    profiles = local_module('config').PROFILES
    actions = make_actions(pair, {name: joblib.load(path) for name, path in BUY_MODELS.items()}, profiles)
    sealed_at = pd.Timestamp.now(tz='UTC')
    if sealed_at >= origin + pd.Timedelta(days=min(HORIZONS)):
        raise ValueError('Buy actions were not available before the first horizon matured')
    check_hashes(guard)
    atomic_joblib(actions, action_path)
    summary = actions.groupby(['profile', 'policy']).action.agg(rows='size', buy_now=lambda c: c.eq('buy_now').sum())
    report = {'status': 'forecast_before_outcomes_matured', 'sealed_at_utc': str(sealed_at),
              'origin_jst': audit['origin_jst'], 'observed_outcome_files_read': 0,
              'rows': len(actions), 'aligned_rows_per_policy_and_profile': len(pair),
              'actions_sha256': file_hash(action_path), 'input_sha256': guard,
              'summary': summary.reset_index().to_dict('records')}
    atomic_json(report_path, report)
    return report_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', required=True, type=Path)
    parser.add_argument('--scope', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps({'report': str(run(args.scope.resolve(), args.contract.resolve()))}))
