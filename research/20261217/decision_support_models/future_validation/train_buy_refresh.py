"""Isolated first-offer buy/wait candidate with time-available base forecasts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from buy_aligned_candidate import KEYS, loss_bounds_action
from buy_joint_cost_candidate import base_pair, fit, infer, local_module, policy, validate_holdout
from fit_first_worker import atomic_joblib
from progress import atomic_json
from stage_cache import file_hash, fingerprint
from train_first_offer_policy import supervised_target

HERE = Path(__file__).resolve().parent
SCENARIOS = (0., .5, .75, 1.)


def read(folder):
    import json
    return json.loads((folder/'report.json').read_text(encoding='utf-8'))


def timed_frame(scope, timed):
    d, dr, dg = validate_holdout(scope, 'demand')
    a, ar, ag = validate_holdout(scope, 'alternative')
    p, receipt = timed/'outcomes.joblib', read(timed)
    start, end = pd.Timestamp(dr['origin_jst']), pd.Timestamp(dr['target_jst'])
    if (receipt['outcomes_sha256'] != file_hash(p) or ar['origin_jst'] != str(start)
            or ar['target_jst'] != str(end) or receipt['contract']['origin_jst'] != str(start)
            or receipt['contract']['target_jst'] != str(end)):
        raise ValueError('First-offer evidence does not match both archived predictors')
    metadata = d.loc[d.recipe.eq('multiclass') & d.horizon_days.eq(1)]
    baseline = base_pair(d, a, metadata)
    timed_rows = joblib.load(p)
    actual = baseline[KEYS+['true_state']].merge(timed_rows[KEYS+['true_state']], on=KEYS, how='outer',
                validate='one_to_one', suffixes=('', '_observed'), indicator=True)
    if not actual._merge.eq('both').all() or not actual.true_state.eq(actual.true_state_observed).all():
        raise ValueError('Archived departure outcomes and first-offer evidence disagree')
    frame = supervised_target(baseline, timed_rows)
    return frame, start, end, {**dg, **ag, str(p): file_hash(p),
                                str(timed/'report.json'): file_hash(timed/'report.json')}


def switch_predictions(frame, demand_dir, alternative_dir):
    result = frame.copy()
    paths = {}
    for kind, directory, recipe, columns in (
        ('demand', demand_dir, 'pooled_hazard', ['p_active', 'p_sold', 'p_deleted']),
        ('alternative', alternative_dir, 'pooled_shallow', ['p_alternative']),
    ):
        path, m = directory/'predictions.joblib', read(directory)
        if (m['contract']['kind'] != kind or m['contract']['replay_origin_jst'] != str(frame.landmark_at.iloc[0])
                or file_hash(path) != m['outputs']['predictions.joblib']):
            raise ValueError('Refit predictions must use the same untouched comparison rows')
        predicted = joblib.load(path)
        picked = predicted.loc[predicted.recipe.eq(recipe), KEYS+columns]
        if picked.duplicated(KEYS).any():
            raise ValueError('Duplicate refit predictions for the same buy key')
        values = picked.set_index(KEYS).loc[pd.MultiIndex.from_frame(frame[KEYS]), columns]
        if not np.isfinite(values.to_numpy(float)).all():
            raise ValueError('No complete probability for refit policy')
        result[columns] = values.to_numpy(float)
        paths.update({str(path): file_hash(path), str(directory/'report.json'): file_hash(directory/'report.json')})
    result['disappearance_probability'] = result.p_sold + result.p_deleted
    return result, paths


def archived_actions(frame, folder, profiles):
    receipt = read(folder)
    p = folder/'policies.joblib'
    if receipt['policy_output_sha256']['policies'] != file_hash(p):
        raise ValueError('Frozen policy actions changed')
    d = joblib.load(p)
    index = pd.MultiIndex.from_frame(frame[KEYS])
    result = {}
    for name in profiles:
        chosen = d.loc[d.profile.eq(name) & d.recipe.eq('market_residual')]
        aligned = chosen.set_index(KEYS, verify_integrity=True).loc[index]
        if any(not np.array_equal(aligned[column], frame[column], equal_nan=True)
               for column in ('true_state', 'true_alternative', 'potential_savings')):
            raise ValueError('Frozen policy uses different scoring outcomes')
        result[name] = aligned.action.to_numpy()
    return result, {str(p): file_hash(p), str(folder/'report.json'): file_hash(folder/'report.json')}


def bootstrap_delta(rows, delta):
    grouped = rows[['event_id']].assign(delta=delta).groupby('event_id').delta.agg(['sum', 'size'])
    if len(grouped) < 2:
        return None
    rng = np.random.default_rng(42)
    selected = rng.integers(len(grouped), size=(2000, len(grouped)))
    stat = grouped['sum'].to_numpy()[selected].sum(1) / grouped['size'].to_numpy()[selected].sum(1)
    return np.quantile(stat, [.025, .975]).tolist()


def compare(frame, refreshed, model, existing, profiles):
    regret = local_module('decision').regret
    old_q, old_amount = infer(frame, model)
    new_q, new_amount = infer(refreshed, model)
    result, rows = {}, []
    for name, params in profiles.items():
        baseline = frame.assign(action='wait')
        choices = {'refreshed_policy': policy(frame, model, params, old_q, old_amount),
                   'refreshed_policy_with_new_probabilities': policy(refreshed, model, params, new_q, new_amount),
                   'archived_market_residual': existing[name],
                   'robust_existing_probabilities': loss_bounds_action(frame, params),
                   'always_buy': 'buy_now', 'always_wait': 'wait'}
        for choice, actions in choices.items():
            scored = frame.assign(action=actions)
            rows.append(scored[KEYS+['action']].assign(profile=name, policy=choice))
            for day, period in scored.groupby('horizon_days'):
                known = period.true_state.ge(0) & period.true_alternative.ge(0)
                slice_ = period.loc[known]
                if slice_.empty:
                    continue
                counts = {'known': len(slice_), 'events': int(slice_.event_id.nunique()), 'unknown': int((~known).sum()),
                          'alternative_absent': int(slice_.true_alternative.eq(0).sum())}
                report = {}
                for success in SCENARIOS:
                    errors = regret(slice_, params, success)
                    delta = errors - regret(baseline.loc[slice_.index], params, success)
                    report[str(success)] = {'mean_regret_yen': float(errors.mean()),
                                            'delta_vs_wait': float(delta.mean()),
                                            'event_bootstrap_95': bootstrap_delta(slice_, delta)}
                enough = counts['known'] >= 200 and counts['events'] >= 5 and counts['alternative_absent'] >= 20
                beats = all(report[str(s)]['event_bootstrap_95'] and
                            report[str(s)]['event_bootstrap_95'][1] < 0 for s in (.5, .75))
                result.setdefault(name, {}).setdefault(str(day), {})[choice] = {
                    **counts, 'scenarios': report,
                    'single_origin_evidence': 'gain_supported' if enough and beats else 'no_robust_gain_verified'}
    return result, pd.concat(rows, ignore_index=True)


def run(priors, validation, frozen_actions, demand, alternative, output):
    rows, anchor, end, guards = timed_frame(*validation)
    original, ready = [], []
    for scope, timed in priors:
        past, _, observed, extra = timed_frame(scope, timed)
        if observed >= anchor:
            raise ValueError('A buy training origin has not matured before validation')
        original.append(past)
        ready.append(observed)
        guards.update(extra)
    if not original:
        raise ValueError('At least one pre-validation origin is required')
    earlier = pd.concat(original, ignore_index=True)
    # The prior scope IDs are already event-scoped. Ongoing IDs do not give
    # supervised training information to this particular replay.
    prior_ids = set(zip(rows.event_id, rows.ticket_id))
    train = earlier.loc[[(e, t) not in prior_ids for e, t in zip(earlier.event_id, earlier.ticket_id)]]
    model = fit(train.loc[train.horizon_days.map(
        lambda h: pd.Timedelta(days=h)).add(train.landmark_at).le(anchor)], anchor)
    latest = pd.concat([earlier, rows], ignore_index=True)
    final = fit(latest.loc[latest.landmark_at.add(pd.to_timedelta(latest.horizon_days, unit='D')).le(end)], end)
    profiles = local_module('config').PROFILES
    existing, extra = archived_actions(rows, frozen_actions, profiles)
    refreshed, forecast_guards = switch_predictions(rows, demand, alternative)
    guards.update(extra)
    guards.update(forecast_guards)
    guards.update({str(p): file_hash(p) for p in (
        Path(__file__), HERE/'buy_joint_cost_candidate.py', HERE/'buy_aligned_candidate.py',
        HERE/'train_first_offer_policy.py', HERE.parent/'buy_timing_model/config.py',
        HERE.parent/'buy_timing_model/decision.py')})
    spec = {'origin_jst': str(anchor), 'training_cutoff_jst': str(end), 'scenarios': list(SCENARIOS),
            'inputs': guards, 'priors_observed_through': list(map(str, ready))}
    dest = output / fingerprint('buy_refresh', spec)[:20]
    if dest.exists():
        saved = read(dest)
        if saved['contract'] != spec or any(file_hash(dest/k) != v for k, v in saved['outputs'].items()):
            raise ValueError('Buy candidate has changed')
        return dest
    report, actions = compare(rows, refreshed, model, existing, profiles)
    if any(file_hash(n) != d for n, d in guards.items()):
        raise ValueError('Buy experiment inputs changed')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='buy_fit_', dir=output) as tmp:
        staging = Path(tmp)/'result'
        staging.mkdir()
        atomic_joblib(final, staging/'candidate.joblib')
        atomic_joblib(actions, staging/'replay_actions.joblib')
        restored = joblib.load(staging/'candidate.joblib')
        probe = rows.iloc[:64]
        for a, b in zip(infer(probe, final), infer(probe, restored)):
            np.testing.assert_array_equal(a, b)
        atomic_json(staging/'report.json', {'status': 'retrospective_candidate_not_promoted', 'contract': spec,
                    'scores': report, 'fit_rows': final['training_rows'], 'replay_fit_rows': model['training_rows'],
                    'final_supported_days': final['supported_days'], 'actual_purchases_observed': False,
                    'training_uses_archived_baseline_probabilities': True,
                    'outputs': {k: file_hash(staging/k) for k in ('candidate.joblib', 'replay_actions.joblib')}})
        staging.rename(dest)
    return dest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior', action='append', nargs=2, type=Path, required=True)
    p.add_argument('--validation', nargs=2, type=Path, required=True)
    for key in ('frozen-actions', 'demand', 'alternative'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--output', type=Path, default=HERE/'artifacts/buy_refresh')
    a = p.parse_args()
    print(run([tuple(z.resolve() for z in pair) for pair in a.prior],
              tuple(z.resolve() for z in a.validation), a.frozen_actions.resolve(),
              a.demand.resolve(), a.alternative.resolve(), a.output.resolve()))
