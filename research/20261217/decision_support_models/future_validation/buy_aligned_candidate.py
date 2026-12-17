"""Compare fixed buy policies on predictions made at identical origins."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from fit_first_worker import atomic_joblib
from progress import atomic_json
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
BUY_DIR = HERE.parent / 'buy_timing_model'
KEYS = ['origin', 'landmark_at', 'event_id', 'ticket_id', 'horizon_days']
SCENARIOS = (0., .5, 1.)
FIXED_ACTIONS = ('buy_now', 'wait', 'uncertain')


def loss_bounds_action(frame, profile):
    """Minimize worst opportunity loss relative to the best action per assumption.

    The lower quartile is a source-time savings proxy, not an observed future
    offer. Independence between departure and replacement is assumed here for
    decision making only. Evaluation uses the observed *joint* outcomes.
    """
    quoted_savings = np.clip(frame.price - frame.market_price_q25, 0, frame.price)
    p_alt = frame.p_alternative.to_numpy(float)
    gain = p_alt * np.maximum(quoted_savings, np.maximum(2000, .05 * frame.price))
    departure = profile['sold_miss_penalty'] * (frame.p_sold + profile['deleted_multiplier'] * frame.p_deleted)
    worst = []
    for ability in SCENARIOS:
        buy, wait = gain * ability, departure * (1 - p_alt * ability)
        best = np.minimum(buy, wait)
        worst.append(np.column_stack([buy - best, wait - best, (buy + wait) / 2 - best]))
    maximum = np.stack(worst, axis=0).max(axis=0)
    risk = maximum.min(axis=1)
    # Ties become human review, not false certainty.
    tied = np.isclose(maximum, risk[:, None], atol=1e-9, rtol=0).sum(axis=1) > 1
    return np.where(tied, 'uncertain', np.asarray(FIXED_ACTIONS)[maximum.argmin(axis=1)])


def align(demand, alternative, metadata):
    demand = demand[KEYS + ['true_state', 'p_active', 'p_sold', 'p_deleted']]
    alternative = alternative[KEYS + ['price', 'true_alternative', 'p_alternative', 'potential_savings']]
    if demand[KEYS].isna().any().any() or alternative[KEYS].isna().any().any():
        raise ValueError('Cannot join missing origin, ticket, time or horizon')
    frame = demand.merge(alternative, on=KEYS, validate='one_to_one')
    meta_keys = ['landmark_at', 'event_id', 'ticket_id']
    attach = metadata[meta_keys + ['price', 'fair_price', 'market_price_q25']]
    frame = frame.merge(attach, on=meta_keys, suffixes=('', '_demand'), how='left',
                        validate='many_to_one', indicator=True)
    if frame.empty or not frame._merge.eq('both').all() or not np.allclose(frame.price, frame.price_demand):
        raise ValueError('Joined predictions disagree on source pricing/context')
    p = frame[['p_active', 'p_sold', 'p_deleted', 'p_alternative']].to_numpy(float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p[:, :3].sum(1), 1):
        raise ValueError('Invalid input probabilities')
    if not frame.true_state.isin([-1, 0, 1, 2]).all() or not frame.true_alternative.isin([-1, 0, 1]).all():
        raise ValueError('Invalid labels')
    known_alt = frame.true_alternative.ge(0)
    if (not np.isfinite(frame.loc[known_alt, 'potential_savings']).all() or
            frame.loc[known_alt, 'potential_savings'].lt(0).any()):
        raise ValueError('Known arrival labels require finite savings')
    frame['market_price_q25'] = frame.market_price_q25.where(frame.market_price_q25.gt(0), frame.price)
    ref = frame.fair_price.where(frame.fair_price.gt(0), frame.price)
    frame['discount_ratio'] = ((ref - frame.price) / ref).clip(-2, 1)
    frame['disappearance_probability'] = frame.p_sold + frame.p_deleted
    return frame.drop(columns=['price_demand', '_merge'])


def evaluate(frame, reports, outputs, pairing):
    from config import PROFILES
    from decision import apply_policy, summarize
    score = {'policy_type': 'score', 'disappear_weight': .25, 'alternative_weight': .25,
             'buy_threshold': .10, 'wait_threshold': .55}
    for (origin, h), part in frame.groupby(['origin', 'horizon_days']):
        bucket = reports.setdefault(origin, {}).setdefault(str(h), {})
        known = part.true_state.ge(0) & part.true_alternative.ge(0)
        bucket['cohort'] = {'all_aligned': len(part), 'both_confirmed': int(known.sum()),
                            'confirmed_alternative_negative': int(part.loc[known, 'true_alternative'].eq(0).sum()),
                            'unknown_either': int((~known).sum())}
        subset = bucket.setdefault('pairings', {}).setdefault(pairing, {})
        for name, profile in PROFILES.items():
            actions = {'robust': loss_bounds_action(part, profile),
                       'fixed_score': apply_policy(part, score).action}
            if pairing == 'baseline':
                actions.update({r: r for r in FIXED_ACTIONS})
            subset[name] = {}
            for method, action in actions.items():
                with_action = part.assign(action=action)
                outputs.append(with_action[KEYS + ['action', 'true_alternative', 'true_state',
                                                   'potential_savings']].assign(
                    pairing=pairing, profile=name, policy=method, outcome_known=known))
                subset[name][method] = (
                    {str(ability): summarize(with_action.loc[known], profile, ability)
                     for ability in SCENARIOS} if known.any() else {'status': 'no_joint_outcomes'})


def read_predictions(folder):
    report_path = folder / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    path = folder / 'predictions.joblib'
    digest = file_hash(path)
    if report['status'] != 'diagnostic_not_promoted' or digest != report['predictions_sha256']:
        raise ValueError('Prediction report/hash mismatch')
    return joblib.load(path), report['selection'], {str(path): digest, str(report_path): file_hash(report_path)}


def run(demand_path, alternative_path, prepared):
    sys.path.insert(0, str(BUY_DIR))
    d, d_choice, guards = read_predictions(demand_path)
    a, a_choice, other = read_predictions(alternative_path)
    guards.update(other)
    metadata = prepared / 'demand_observed.joblib'
    manifest = metadata.with_suffix('.manifest.json')
    digest = file_hash(metadata)
    if digest != json.loads(manifest.read_text(encoding='utf-8'))['frame_sha256']:
        raise ValueError('Frozen pricing context hash mismatch')
    guards[str(metadata)] = digest
    guards.update({str(p): file_hash(p) for p in [manifest, Path(__file__), BUY_DIR / 'decision.py',
                                                 BUY_DIR / 'config.py']})
    contract = {'files': guards, 'demand_choice': d_choice, 'alternative_choice': a_choice,
                'scenarios': list(SCENARIOS)}
    root = HERE / 'artifacts' / 'buy_aligned_candidate' / fingerprint('buy_aligned_candidate', contract)[:20]
    root.mkdir(parents=True, exist_ok=False)
    context = joblib.load(metadata)
    reports, outputs, canonical = {}, [], None
    for pairing, dr, ar in [('baseline', 'multiclass', 'independent'),
                            ('demand_only', d_choice, 'independent'),
                            ('alternative_only', 'multiclass', a_choice),
                            ('both_candidates', d_choice, a_choice)]:
        frame = align(d[d.recipe.eq(dr)], a[a.recipe.eq(ar)], context)
        labels = frame[KEYS + ['true_state', 'true_alternative', 'potential_savings']].sort_values(KEYS)
        if canonical is None:
            canonical = labels.reset_index(drop=True)
        else:
            pd.testing.assert_frame_equal(canonical, labels.reset_index(drop=True))
        evaluate(frame, reports, outputs, pairing)
    if any(file_hash(p) != digest for p, digest in guards.items()):
        raise ValueError('An input changed during evaluation')
    actions = root / 'actions.joblib'
    atomic_joblib(pd.concat(outputs, ignore_index=True), actions)
    report = root / 'report.json'
    atomic_json(report, {'status': 'diagnostic_not_promoted', 'contract': contract,
                         'actual_purchases_observed': False, 'evaluation': reports,
                         'actions_sha256': file_hash(actions),
                         'limitations': 'Candidate policies fixed, no fitting to these outcomes. '
                         'Method choices made at source_6; source_7 is their later comparison. '
                         'Comparisons are conditional on both labels; savings are observed offers, not executions.'})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['demand', 'alternative', 'prepared']:
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.demand.resolve(), args.alternative.resolve(), args.prepared.resolve()))
