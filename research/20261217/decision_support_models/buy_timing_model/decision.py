"""Scoring, actions, and historically testable regret definitions."""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_policy(frame: pd.DataFrame, policy: dict) -> pd.DataFrame:
    result = frame.copy()
    kind = policy.get('policy_type', 'score')
    if kind == 'constant':
        action = policy.get('action')
        if action not in {'buy_now', 'wait', 'uncertain'}:
            raise ValueError('Unknown constant policy action')
        result['decision_score'] = np.nan
        result['action'] = action
        return result
    if kind == 'price_only':
        result['decision_score'] = result.discount_ratio
        result['action'] = np.where(result.discount_ratio.ge(policy['buy_threshold']), 'buy_now', 'wait')
        return result
    if kind != 'score':
        raise ValueError('Unknown policy_type: ' + str(kind))
    result["decision_score"] = (
        result.discount_ratio
        + policy["disappear_weight"] * result.disappearance_probability
        - policy["alternative_weight"] * result.p_alternative
    )
    result["action"] = "uncertain"
    result.loc[result.p_alternative.ge(policy["wait_threshold"]), "action"] = "wait"
    result.loc[result.decision_score.ge(policy["buy_threshold"]), "action"] = "buy_now"
    return result


def regret(frame: pd.DataFrame, profile: dict, replacement_success_probability=1.0) -> np.ndarray:
    """Legacy proxy by default; optional fixed-assumption sensitivity only.

    Success is not estimated from these snapshots. Reports must not describe
    these scenarios as realized purchasing profits or choose the assumption
    that makes a policy win.
    """
    success = float(replacement_success_probability)
    if not np.isfinite(success) or not 0 <= success <= 1:
        raise ValueError('Replacement success assumption must be in [0, 1]')
    savings = pd.to_numeric(frame.potential_savings, errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
    buy_regret = savings * success
    sold_miss = frame.true_state.eq(1).to_numpy(float) * profile["sold_miss_penalty"]
    deleted_miss = frame.true_state.eq(2).to_numpy(float) * profile["sold_miss_penalty"] * profile["deleted_multiplier"]
    no_replacement = 1 - success * frame.true_alternative.clip(0, 1).to_numpy(float)
    wait_regret = (sold_miss + deleted_miss) * no_replacement
    actions = frame.action.to_numpy()
    # 'uncertain' represents human review; score it conservatively as the
    # average of immediate purchase and waiting opportunity losses.
    return np.where(actions == "buy_now", buy_regret, np.where(actions == "wait", wait_regret, (buy_regret + wait_regret) / 2))


def summarize(frame: pd.DataFrame, profile: dict, replacement_success_probability=1.0) -> dict:
    values = regret(frame, profile, replacement_success_probability)
    return {
        "rows": int(len(frame)),
        "mean_regret_yen": float(np.mean(values)),
        "median_regret_yen": float(np.median(values)),
        "actions": {str(key): int(value) for key, value in frame.action.value_counts().items()},
    }


def assumption_sensitivity(frame: pd.DataFrame, profile: dict) -> dict:
    """Predeclared scenarios, not fitted or selected on evaluation outcomes."""
    return {'actual_purchase_execution_observed': False,
            'scenario_probabilities_are_assumptions_not_estimates': True,
            'scenarios': {str(success): {
                'fixed_policy': summarize(frame, profile, success),
                'always_buy': summarize(frame.assign(action='buy_now'), profile, success),
                'always_wait': summarize(frame.assign(action='wait'), profile, success),
                'always_review': summarize(frame.assign(action='uncertain'), profile, success)}
                for success in (0.0, 0.5, 1.0)}}


def opportunity_timing(frame: pd.DataFrame) -> dict:
    """Describe observed order and first-vs-best price, not realized utility.

    Poll timestamps are detection times, not exact seller/sale times. A listed
    offer at one poll does not establish continuous availability or execution.
    """
    required = {'first_alternative_observed_at', 'first_alternative_savings',
                'best_alternative_savings', 'exit_observed_at'}
    if not required.issubset(frame):
        return {'status': 'insufficient_evidence', 'reason': 'Dated opportunity columns not recorded'}
    positive = frame.true_alternative.eq(1)
    first = pd.to_datetime(frame.first_alternative_observed_at, errors='coerce')
    exit_at = pd.to_datetime(frame.exit_observed_at, errors='coerce')
    known = positive & first.notna()
    exited = known & frame.true_state.isin([1, 2]) & exit_at.notna()
    earliest = pd.to_numeric(frame.first_alternative_savings, errors='coerce')
    best = pd.to_numeric(frame.best_alternative_savings, errors='coerce')
    return {'status': 'observed_timing_diagnostic_only', 'actual_purchase_execution_observed': False,
        'rows': len(frame), 'positive_alternative_rows': int(positive.sum()),
        'dated_positive_rows': int(known.sum()),
        'alternative_observed_before_exit_detection': int((exited & first.lt(exit_at)).sum()),
        'alternative_observed_after_exit_detection': int((exited & first.gt(exit_at)).sum()),
        'same_detection_time_order_unknown': int((exited & first.eq(exit_at)).sum()),
        'mean_first_observed_savings_yen': float(earliest[known].mean()) if known.any() else None,
        'mean_hindsight_best_savings_yen': float(best[known].mean()) if known.any() else None,
        'warning': 'Observation order only; neither purchasability nor realized profit is proven. Legacy loss is unchanged.'}
