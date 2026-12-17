"""Separate frozen-model ranking errors from cumulative probability reconciliation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from demand_rank_candidate import logical_key, predict
from demand_refinement_metrics import ranking_at_fraction
from evaluate_frozen_holdout import (DECISION, HERE, input_paths, load_recipe, manual_paths,
                                    read_json, read_scope, source_features)
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from progress import atomic_json
from snapshot_inputs import pair_identities
from stage_cache import file_hash, fingerprint
from verify_holdout_outputs import KEYS, load_verified

PROBABILITIES = ['p_active', 'p_sold', 'p_deleted']
RAW = ['raw_' + name for name in PROBABILITIES]


def horizon_stats(frame, columns):
    valid = frame.loc[frame.true_state.ge(0)]
    y = valid.true_state.astype(int)
    sold = y.eq(1)
    return {'rows': len(frame), 'known': len(valid), 'sold': int(sold.sum()),
            'events': int(valid.event_id.nunique()),
            'sold_ap': float(average_precision_score(sold, valid[columns[1]])) if sold.nunique() == 2 else None,
            'log_loss': float(log_loss(y, valid[columns].to_numpy(float), labels=[0, 1, 2])) if len(valid) else None,
            'top_10_percent': ranking_at_fraction(frame.assign(
                **{out: frame[src] for out, src in zip(PROBABILITIES, columns)})) if len(frame) else None}


def compare(frame):
    result = {}
    for (recipe, horizon), rows in frame.groupby(['recipe', 'horizon_days'], sort=True):
        item = result.setdefault(recipe, {}).setdefault(str(horizon), {})
        for description, subset in [('all', rows), ('unseen_ticket_and_description',
                rows.loc[~(rows.seen_training_ticket | rows.seen_training_description)])]:
            item[description] = {'before': horizon_stats(subset, RAW), 'after': horizon_stats(subset, PROBABILITIES),
                'probability_changed_rows': int(
                    (np.abs(subset.p_sold-subset.raw_p_sold) > 1e-8).sum())}
    return result


def day3_uncertainty(frame, samples=1000):
    df = frame.loc[frame.horizon_days.eq(3) & frame.true_state.ge(0)
                   & ~(frame.seen_training_ticket | frame.seen_training_description)]
    base = df.loc[df.recipe.eq('multiclass')].set_index(KEYS, verify_integrity=True).sort_index()
    other = df.loc[df.recipe.eq('factorized_shallow')].set_index(KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_series_equal(base.true_state, other.true_state, check_exact=True)
    if base.true_state.eq(1).nunique() != 2:
        return {'events': 0, 'valid_draws': 0}
    events = base.index.get_level_values('event_id')
    codes, unique = pd.factorize(events, sort=True)
    if len(unique) < 2:
        return {'events': int(len(unique)), 'valid_draws': 0}
    draws = np.random.default_rng(42).multinomial(len(unique), [1/len(unique)]*len(unique), size=samples)
    y, intervals = base.true_state.eq(1).to_numpy(), {'before': [], 'after': []}
    for draw in draws:
        weights = draw[codes]
        if not (weights[y].sum() and weights[~y].sum()):
            continue
        for phase, score in [('before', 'raw_p_sold'), ('after', 'p_sold')]:
            intervals[phase].append(float(
                average_precision_score(y, other[score], sample_weight=weights)-
                average_precision_score(y, base[score], sample_weight=weights)))
    return {'events': int(len(unique)), 'valid_draws': len(intervals['after']),
            'candidate_minus_baseline_paired_event_sensitivity_95': {
                k: np.quantile(values, [.025, .975]).tolist() if values else None
                for k, values in intervals.items()}}


def run(scope, frozen_demand):
    sys.path.insert(0, str(DECISION / 'demand_state_model'))
    from probability_paths import project_probability_paths
    _, plan = read_scope(scope)
    report, saved, hashes = load_verified(scope, 'demand')
    verification = scope / 'holdout_verification.json'
    proof = read_json(verification)
    if (proof['status'] != 'verified_diagnostic'
            or any(proof['input_hashes'].get(name) != sha for name, sha in hashes.items())
            or (report['origin_jst'], report['target_jst']) != (plan['start_jst'], plan['end_jst'])):
        raise ValueError('Need the verified demand holdout predictions')
    start = pd.Timestamp(plan['start_jst'])
    frozen, meta = load_recipe(frozen_demand, 'demand', start)
    if meta['model_sha256'] != report['training_model_sha256']:
        raise ValueError('Frozen demand weights differ from the previous predictions')
    source, target, files = input_paths(scope, plan)
    manual = manual_paths()
    guard_paths = [Path(__file__), verification, scope / 'scope.json', scope / 'normalized_snapshots.json',
                   scope / 'holdout_fair_price.json', scope / 'holdout_fair_price.joblib',
                   frozen_demand / 'report.json', frozen_demand / 'models.joblib',
                   HERE / 'evaluate_frozen_holdout.py', HERE / 'demand_rank_candidate.py',
                   HERE / 'demand_refinement_metrics.py', HERE / 'snapshot_inputs.py',
                   *[DECISION / 'demand_state_model' / (name+'.py')
                     for name in ('probability_paths', 'data_loader', 'features', 'config')],
                   *manual.values(), *files.values(), *[scope / name for name in hashes]]
    guards = {str(p): file_hash(p) for p in guard_paths}
    guards.update(read_json(scope / 'normalized_snapshots.json')['files'])
    contract = {'inputs': guards, 'origin': plan['start_jst'], 'target': plan['end_jst'],
                'no_tuning': True}
    dest = HERE / 'artifacts' / 'demand_projection_diagnostics' / fingerprint('demand_projection_diagnostics', contract)[:20]
    result = dest / 'report.json'
    output = dest / 'projections.joblib'
    if result.is_file():
        previous = read_json(result)
        if previous['contract'] != contract or previous['output_sha256'] != file_hash(output):
            raise ValueError('Saved demand diagnostic differs from its receipt')
        return result
    frame = source_features('demand', source, scope, files, start, manual)
    aliases = pair_identities([source, target])
    frame['ticket_id'] = [logical_key(row.event_id, row.ticket_id, aliases) for row in frame.itertuples()]
    base = frame[['ticket_id','event_id','landmark_at']].assign(origin='heldout_november')
    outputs, inversions = [], {}
    for recipe, bundle in frozen.items():
        x = frame[bundle['features']]
        raw = np.stack([predict(bundle['estimators'][str(h)], x) for h in HORIZONS], axis=1)
        projected = np.clip(project_probability_paths(raw), 0, 1)
        inversions[recipe] = {'raw_sold_paths_with_decrease': int((np.diff(raw[:,:,1], axis=1) < -1e-9).any(1).sum()),
                             'raw_deleted_paths_with_decrease': int((np.diff(raw[:,:,2], axis=1) < -1e-9).any(1).sum())}
        for i, day in enumerate(HORIZONS):
            part = base.assign(recipe=recipe, horizon_days=day)
            part[RAW], part[PROBABILITIES] = raw[:, i, :], projected[:, i, :]
            outputs.append(part)
    ordered = KEYS + ['recipe']
    predictions = pd.concat(outputs, ignore_index=True).sort_values(ordered).reset_index(drop=True)
    saved = saved.sort_values(ordered).reset_index(drop=True)
    pd.testing.assert_frame_equal(predictions[ordered], saved[ordered], check_exact=True)
    if not np.allclose(predictions[PROBABILITIES], saved[PROBABILITIES], atol=1e-8, rtol=0):
        raise ValueError('Recovered probability paths disagree with the frozen evaluation')
    copied = ['true_state', 'seen_training_ticket', 'seen_training_description', 'horizon_complete']
    predictions[copied] = saved[copied]
    stats, confidence = compare(predictions), day3_uncertainty(predictions)
    if any(file_hash(p) != v for p, v in guards.items()):
        raise ValueError('Frozen evidence changed during the ranking diagnosis')
    dest.mkdir(parents=True, exist_ok=True)
    atomic_joblib(predictions, output)
    atomic_json(result, {'status':'diagnostic_only', 'contract':contract, 'output_sha256':file_hash(output),
                         'metrics':stats, 'inversions':inversions, 'three_day_sensitivity':confidence,
                         'no_training_or_selection':True})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', required=True, type=Path)
    parser.add_argument('--frozen-demand', required=True, type=Path)
    args = parser.parse_args()
    print(run(args.scope.resolve(), args.frozen_demand.resolve()))
