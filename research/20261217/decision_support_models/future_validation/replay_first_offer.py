"""Re-score fixed holdout decisions using the first observed qualifying offer."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from buy_joint_cost_candidate import local_module
from demand_observations import ActiveObservationIndex
from evaluate_frozen_holdout import (HERE, DECISION, MODEL_DIRS, actuals, input_paths,
                                    manual_paths, read_json, read_scope, source_features)
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from observation import coverage_records, demand_label, read_snapshot
from progress import atomic_json
from snapshot_inputs import pair_identities
from stage_cache import file_hash, fingerprint
from verify_holdout_outputs import KEYS, load_verified

SCENARIOS = (0., .25, .5, .75, 1.)
OLD_POLICIES = {('baseline', 'wait'): 'always_wait',
                ('baseline', 'buy_now'): 'always_buy',
                ('baseline', 'fixed_score'): 'fixed_score',
                ('baseline', 'robust'): 'original_robust',
                ('alternative_only', 'robust'): 'alternative_only_robust',
                ('both_candidates', 'robust'): 'both_candidates_robust'}
OUTCOMES = ['true_state', 'true_alternative', 'potential_savings']


def alt_timing(scope, source, target, files, manual, start, end, cap, expected):
    # No fitting or prediction. Reconstruct exactly the original labeler input.
    frame = source_features('alternative', source, scope, files, start, manual)
    evidence = {}
    labels, savings = actuals('alternative', source, target, frame, start, end, files, manual,
                              cap, opportunities=evidence)
    parts = []
    for h in HORIZONS:
        part = frame[['ticket_id', 'event_id', 'landmark_at']].assign(
            origin='heldout_november', horizon_days=h, true_alternative=np.asarray(labels[h], dtype=int),
            potential_savings=savings[h])
        if h in evidence:
            for name, values in pd.DataFrame(evidence[h]).items():
                part[name] = values.to_numpy()
        parts.append(part)
    replay = pd.concat(parts, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    columns = KEYS + ['true_alternative', 'potential_savings']
    pd.testing.assert_frame_equal(replay[columns], expected[columns].sort_values(KEYS).reset_index(drop=True),
                                  check_exact=True)
    for name in ('first_alternative_observed_at', 'best_alternative_observed_at'):
        replay[name] = pd.to_datetime(replay[name], errors='raise')
    validate_offer_timing(replay, start, end)
    return replay


def validate_offer_timing(replay, start, end):
    first, best = replay.first_alternative_observed_at, replay.best_alternative_observed_at
    amount, hindsight = replay.first_alternative_savings, replay.best_alternative_savings
    deadline = replay.landmark_at + pd.to_timedelta(replay.horizon_days, unit='D')
    positive = replay.true_alternative.eq(1)
    recorded = first.notna() | best.notna() | amount.notna() | hindsight.notna()
    valid = (first.gt(start) & best.ge(first) & best.le(deadline) & deadline.le(end)
             & np.isfinite(amount) & np.isfinite(hindsight) & amount.gt(0) & hindsight.ge(amount)
             & np.isclose(hindsight, replay.potential_savings, atol=1e-7, rtol=0.))
    if not recorded.eq(positive).all() or not valid[positive].all():
        raise ValueError('Missing, inconsistent, or premature first/best offer evidence')


def class_order(first, exit_at, last_active):
    """What the evidence can establish; detection time is not real exit time."""
    if pd.isna(exit_at):
        return 'missing_exit_detection'
    if first == exit_at:
        return 'same_second_unknown'
    if first > exit_at:
        return 'alternative_after_exit_detection'
    if pd.notna(last_active) and first <= last_active:
        return 'original_confirmed_active_at_or_after_alternative'
    return 'alternative_inside_exit_observation_gap'


def attach_order(part, source, target, start, end):
    identities = pair_identities([source, target])
    initial = read_snapshot(source, identities).set_index('logical_id', verify_integrity=True)
    final = read_snapshot(target, identities).set_index('logical_id', verify_integrity=True)
    ids = set(part.loc[part.true_state.isin([1, 2]), 'ticket_id'])
    active = ActiveObservationIndex(coverage_records([source, target]), identities, cutoff=end, wanted=ids)
    witnesses = {}
    for r in part.itertuples():
        if r.true_alternative != 1 or r.true_state < 0:
            result = ('no_confirmed_pair', None, None)
        elif r.true_state == 0:
            result = ('original_confirmed_active_at_endpoint', None, None)
        else:
            before, after = initial.loc[r.ticket_id], final.loc[r.ticket_id]
            if demand_label(before, after, start, r.horizon_days) != r.true_state:
                raise ValueError('Saved terminal label has no matching dated provenance')
            exit_at = after.sold_at if r.true_state == 1 else after.last_observed_at
            last_initial = before.last_observed_at
            times = active.times.get(r.ticket_id, [])
            pos = bisect_left(times, exit_at)
            if pos < len(times) and times[-1] > exit_at:
                # Conflicting later positive observation may be a relisting,
                # clock disagreement, or a changed alias; do not order it.
                result = ('terminal_conflicts_with_later_active_observation', exit_at, None)
            else:
                witness = max(last_initial, times[pos-1]) if pos else last_initial
                result = (class_order(r.first_alternative_observed_at, exit_at, witness), exit_at, witness)
        witnesses[(r.ticket_id, r.horizon_days)] = result
    result = part.copy()
    result[['order', 'exit_detected_at', 'last_positive_active_before_exit']] = pd.DataFrame(
        [witnesses[(r.ticket_id, r.horizon_days)] for r in part.itertuples()], index=part.index)
    return result, active.audit


def fixed_actions(scope, joint_report, original, other_guards):
    tuples = list(zip(original.pairing, original.policy))
    selected = np.fromiter((key in OLD_POLICIES for key in tuples), dtype=bool, count=len(tuples))
    actions = original.loc[selected, KEYS + OUTCOMES + ['profile', 'action']].copy()
    actions['policy'] = [OLD_POLICIES[key] for key, ok in zip(tuples, selected) if ok]
    if joint_report:
        report = read_json(joint_report)
        reports_path = scope / 'demand_holdout_report.json'
        if (report['status'] != 'diagnostic_not_promoted' or Path(report['scope']) != scope
                or not set(report['predictions'].items()).issubset(set(other_guards.items()))
                or str(reports_path) not in report['predictions']):
            raise ValueError('Joint candidate was not evaluated on these exact forecasts')
        path = joint_report.with_name('actions.joblib')
        if file_hash(path) != report['action_sha256']:
            raise ValueError('Joint candidate actions changed')
        joint = joblib.load(path)
        actions = pd.concat([actions, joint.loc[joint.policy.eq('joint_cost'), actions.columns]],
                            ignore_index=True)
    return actions


def supported_candidates(actions, cohort, profiles):
    """Assign actions only before reading any alternative timing for scoring."""
    if (actions.duplicated(KEYS + ['profile', 'policy']).any()
            or set(actions.profile) != set(profiles)
            or not actions.action.isin(['buy_now', 'wait', 'uncertain']).all()):
        raise ValueError('An action method is missing, invalid, or appears twice')
    labels = cohort[KEYS + OUTCOMES].sort_values(KEYS).reset_index(drop=True)
    for _, method in actions.groupby(['profile', 'policy']):
        pd.testing.assert_frame_equal(method[KEYS + OUTCOMES].sort_values(KEYS).reset_index(drop=True), labels)


def apply_scores(cohort, actions):
    preferences = local_module('config').PROFILES
    summarize = local_module('decision').summarize
    supported_candidates(actions, cohort, preferences)
    known = cohort.loc[cohort.true_state.ge(0) & cohort.true_alternative.ge(0)].copy()
    known['first_savings_for_proxy'] = known.first_alternative_savings.where(known.true_alternative.eq(1), 0.)
    observed = actions.drop(columns=OUTCOMES).merge(known, on=KEYS, validate='many_to_one')
    report = {}
    for h, all_rows in cohort.groupby('horizon_days'):
        h = int(h)
        per_horizon = known.loc[known.horizon_days.eq(h)]
        positive = per_horizon.loc[per_horizon.true_alternative.eq(1)]
        paired_terminal = positive.loc[positive.true_state.isin([1, 2])]
        item = report[str(h)] = {
            'aligned_rows': len(all_rows), 'both_observed': len(per_horizon),
            'known_alternative_absent': int(per_horizon.true_alternative.eq(0).sum()),
            'joint_positive_terminal': len(paired_terminal),
            'terminal_order_counts': {str(k): int(v) for k, v in paired_terminal.order.value_counts().items()},
            'positive_offer_rows': len(positive), 'became_cheaper_after_first': int(
                positive.best_alternative_savings.gt(positive.first_alternative_savings).sum()),
            'mean_first_savings_yen': float(positive.first_alternative_savings.mean()) if len(positive) else None,
            'mean_hindsight_best_savings_yen': float(positive.best_alternative_savings.mean()) if len(positive) else None,
            'scores': {}}
        for (profile, name), rows in observed.loc[observed.horizon_days.eq(h)].groupby(['profile', 'policy']):
            first = rows.assign(potential_savings=rows.first_savings_for_proxy)
            method = item['scores'].setdefault(profile, {}).setdefault(name, {})
            for success in SCENARIOS:
                first_score = summarize(first, preferences[profile], success)
                last_score = summarize(rows, preferences[profile], success)
                method[str(success)] = {'first_offer': first_score, 'hindsight_best': last_score}
    return report


def run(scope, joint_report=None):
    import inspect
    from alternative_labels import AlternativeLabels
    from observation import observed_arrival_offers
    sys.path.insert(0, str(DECISION / MODEL_DIRS['alternative']))
    _, plan = read_scope(scope)
    signature = scope / 'holdout_verification.json'
    verified = read_json(signature)
    if verified['status'] != 'verified_diagnostic':
        raise ValueError('Verified frozen predictions/actions are required for replay')
    dr, d, dg = load_verified(scope, 'demand')
    ar, a, ag = load_verified(scope, 'alternative')
    br, b, bg = load_verified(scope, 'buy')
    receipt_hashes = {**dg, **ag, **bg}
    if (receipt_hashes != verified['input_hashes']
            or {(doc['origin_jst'], doc['target_jst']) for doc in [dr, ar, br, verified]}
            != {(plan['start_jst'], plan['end_jst'])}):
        raise ValueError('Saved predictions, actions, and observation plan disagree')
    holdout_hashes = {str(scope / k): v for k, v in receipt_hashes.items()}
    paths = [Path(__file__), Path(inspect.getfile(actuals)), Path(inspect.getfile(AlternativeLabels)),
             Path(inspect.getfile(ActiveObservationIndex)), Path(inspect.getfile(observed_arrival_offers)),
             HERE / 'snapshot_inputs.py', HERE / 'evidence_jsonl.py',
             DECISION / 'buy_timing_model' / 'decision.py', DECISION / 'buy_timing_model' / 'config.py',
             DECISION / MODEL_DIRS['alternative'] / 'data_loader.py',
             DECISION / MODEL_DIRS['alternative'] / 'features.py',
             DECISION / MODEL_DIRS['alternative'] / 'config.py',
             signature, scope / 'scope.json', scope / 'normalized_snapshots.json',
             scope / 'decision_semantic_report.json']
    if joint_report:
        paths += [joint_report, joint_report.with_name('actions.joblib')]
    guards = {**holdout_hashes, **{str(p): file_hash(p) for p in paths}}
    selected = fixed_actions(scope, joint_report, b, holdout_hashes)
    source, target, files = input_paths(scope, plan)
    manual = manual_paths()
    guards.update({str(p): file_hash(p) for p in [*files.values(), *manual.values()]})
    guards.update(read_json(scope / 'normalized_snapshots.json')['files'])
    guards.update(plan['contract']['manifests'])
    contract = {'inputs': guards, 'scenarios': list(SCENARIOS), 'origin_jst': plan['start_jst'],
                'target_jst': plan['end_jst'], 'first_offer_rule': 'choose only within earliest qualifying timestamp'}
    out = HERE / 'artifacts' / 'first_offer_replay' / fingerprint('first_offer_replay', contract)[:20]
    report_path = out / 'report.json'
    timed_path = out / 'outcomes.joblib'
    if report_path.exists():
        previous = read_json(report_path)
        if previous['contract'] != contract or file_hash(timed_path) != previous['outcomes_sha256']:
            raise ValueError('Completed chronological replay changed')
        return report_path
    start, end = pd.Timestamp(plan['start_jst']), pd.Timestamp(plan['end_jst'])
    print(f'First-offer reconstruction: {start} -> {end}', flush=True)
    timing = alt_timing(scope, source, target, files, manual, start, end,
                        plan['contract']['alternative_label_days'], a.loc[a.recipe.eq('independent')])
    common = d.loc[d.recipe.eq('multiclass'), KEYS + ['true_state']].merge(timing, on=KEYS, validate='one_to_one')
    print('Attaching terminal and positively observed active timestamps', flush=True)
    outcomes, audit = attach_order(common, source, target, start, end)
    scores = apply_scores(outcomes, selected)
    if any(file_hash(p) != digest for p, digest in guards.items()):
        raise ValueError('Evidence or predictions changed during replay')
    out.mkdir(parents=True, exist_ok=True)
    atomic_joblib(outcomes, timed_path)
    atomic_json(report_path, {'status': 'diagnostic_not_promoted', 'contract': contract,
        'actual_purchase_execution_observed': False, 'outcomes_sha256': file_hash(timed_path),
        'active_poll_audit': audit, 'horizons': scores,
        'limitations': 'First evidenced compatible affordable offer, not proven first real offer. '
        'Ties use lowest price available in that observed second. Exit detection is not the exact exit. '
        'Hypothetical acquisition rates and unchanged proxy miss costs; policies unchanged. '
        'Waiting can reach a later alternative even after the original disappears.'})
    return report_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', required=True, type=Path)
    parser.add_argument('--joint-report', type=Path)
    args = parser.parse_args()
    print(run(args.scope.resolve(), args.joint_report.resolve() if args.joint_report else None))
