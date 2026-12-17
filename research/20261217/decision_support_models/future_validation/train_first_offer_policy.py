"""Fit and compare fixed buy policies with historical first-offer supervision."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from alternative_horizon_candidate import LabelProgress, load_frozen_target
from alternative_labels import AlternativeLabels
from buy_aligned_candidate import read_predictions
from buy_joint_cost_candidate import (DEVELOPMENT_ORIGINS, HERE, KEYS, SCENARIOS, base_pair, features,
                                      fit, infer, local_module, policy, read_json, validate_holdout)
from evaluate_frozen_holdout import DECISION, MODEL_DIRS
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from observation import arrival_records, coverage_records, read_snapshot, snapshot_end
from progress import atomic_json
from snapshot_inputs import pair_identities
from stage_cache import file_hash, fingerprint

LABELS = ['true_state', 'true_alternative', 'potential_savings']
FIRST = 'first_alternative_savings'


def supervised_target(frame, timing):
    """Require the original keys and labels before replacing the savings target."""
    columns = KEYS + ['true_alternative', 'potential_savings']
    checked = frame.merge(timing[columns + [FIRST]], on=KEYS, validate='one_to_one',
                          suffixes=('', '_replay'), how='left', indicator=True)
    known = checked.true_alternative.ge(0)
    yes = checked.true_alternative.eq(1)
    amount = checked.loc[yes, FIRST].to_numpy(float)
    if (not checked._merge.eq('both').all()
            or not checked.true_alternative.eq(checked.true_alternative_replay).all()
            or not np.array_equal(checked.loc[known, 'potential_savings'],
                                  checked.loc[known, 'potential_savings_replay'])
            or not np.isfinite(amount).all() or (amount <= 0).any()
            or (amount > checked.loc[yes, 'potential_savings']).any()
            or checked.loc[~yes, FIRST].notna().any()):
        raise ValueError('First-offer evidence is missing, leaked, or disagrees with the frozen outcomes')
    return frame.assign(potential_savings=np.where(yes, checked[FIRST],
                                 np.where(known, 0., np.nan))).reset_index(drop=True)


def reconstruct(history, original, sources, target, context, cutoff):
    from config import MIN_SAVINGS_YEN, MIN_SAVINGS_PCT, SEMANTIC_COMPARABLE_FIELDS
    tickets = load_frozen_target(target, context)
    target_polls = coverage_records([target])
    parts = []
    groups = original.groupby('origin', sort=True)
    for origin, paired in groups:
        moments = paired.landmark_at.unique()
        if len(moments) != 1:
            raise ValueError('Each historical forecast origin must be one saved time')
        start = pd.Timestamp(moments[0])
        source = sources[origin]
        identities = pair_identities([source, target])
        initial, actual = read_snapshot(source, identities), read_snapshot(target, identities)
        if snapshot_end(initial) != start or snapshot_end(actual) != cutoff:
            raise ValueError('Prediction origin or cutoff disagrees with the certified snapshots')
        arrivals = actual.loc[~actual.logical_id.isin(initial.logical_id)]
        candidates = tickets.loc[tickets.ticket_id.isin(arrivals.ticket_id)]
        records = [*coverage_records([source]), *target_polls]
        labeler = AlternativeLabels(candidates, arrivals, arrival_records(target, identities), records, start,
            ['quantity', 'ticket_type', 'name_type', *SEMANTIC_COMPARABLE_FIELDS],
            MIN_SAVINGS_YEN, MIN_SAVINGS_PCT, LabelProgress())
        cohort = history.loc[history.landmark_at.eq(start)].copy()
        cohort.attrs = {}
        if cohort.empty:
            raise ValueError('No frozen source features for historical scope')
        print(f'Reconstructing compatible first offers at {origin}: {len(cohort):,} listings', flush=True)
        for day in HORIZONS:
            if start + pd.Timedelta(days=day) > cutoff:
                raise ValueError('The historical offer horizon is not mature')
            labels, savings = labeler.for_horizon(cohort, day)
            # Compare the reconstructed labels with the frozen preparation,
            # before comparing to the out-of-time predictions' joined cohort.
            if (not np.array_equal(labels, cohort[f'alternative_{day}d'])
                    or not np.array_equal(savings, cohort[f'potential_savings_{day}d'])):
                raise ValueError(f'{origin}/{day}d replay differs from prepared alternative labels')
            dates = pd.DataFrame(labeler.opportunities[str(day)])
            known = np.asarray(labels) == 1
            times = pd.to_datetime(dates.first_alternative_observed_at, errors='raise')
            if (not times.notna().eq(known).all()
                    or not times.loc[known].between(start, start+pd.Timedelta(days=day),
                                                   inclusive='right').all()):
                raise ValueError('First observed outcome is outside its certified window')
            parts.append(cohort[['event_id', 'ticket_id', 'landmark_at']].assign(
                origin=origin, horizon_days=day, true_alternative=labels, potential_savings=savings,
                first_alternative_observed_at=times.to_numpy(), **{FIRST: dates[FIRST].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def score_pair(frame, first, models):
    summarize = local_module('decision').summarize
    profiles = local_module('config').PROFILES
    known = frame.true_state.ge(0) & frame.true_alternative.ge(0)
    predictions = {name: infer(frame, bundle) for name, bundle in models.items()}
    report, actions = {}, []
    for h in sorted(first.horizon_days.unique()):
        mask = first.horizon_days.eq(h)
        valid = mask & known
        item = report[str(h)] = {'rows': int(mask.sum()), 'both_known': int(valid.sum()),
                                 'regression': {}, 'profiles': {}}
        for name, (_, savings) in predictions.items():
            if valid.any():
                residual = savings[valid] - first.loc[valid, 'potential_savings'].to_numpy()
                item['regression'][name] = {
                    'mae_yen': float(np.abs(residual).mean()),
                    'rmse_yen': float(np.sqrt(np.mean(residual ** 2))),
                    'mean_error_yen': float(residual.mean()),
                }
    for name, profile in profiles.items():
        recipes = {kind: policy(frame, models[kind], profile, probability, savings)
                   for kind, (probability, savings) in predictions.items()}
        recipes['always_wait'] = 'wait'
        for recipe, action in recipes.items():
            acted = first.assign(action=action)
            actions.append(acted[KEYS + LABELS + ['action']].assign(profile=name, recipe=recipe))
            for h, part in acted.loc[known].groupby('horizon_days'):
                report[str(h)]['profiles'].setdefault(name, {})[recipe] = {
                    str(s): summarize(part, profile, s) for s in SCENARIOS}
    return report, pd.concat(actions, ignore_index=True)


def run(demand, alternative, prepared, replay_folders):
    sys.path.insert(0, str(DECISION / MODEL_DIRS['alternative']))
    d, _, guards = read_predictions(demand)
    a, _, checks = read_predictions(alternative)
    guards.update(checks)
    manifest = prepared / 'manifest.json'
    parent = Path(read_json(manifest)['parent_prepared'])
    frames = {}
    for kind in ('demand', 'alternative'):
        path = prepared / f'{kind}_observed.joblib'
        metadata = path.with_suffix('.manifest.json')
        meta = read_json(metadata)
        digest = file_hash(path)
        if meta['frame_sha256'] != digest:
            raise ValueError(f'Frozen {kind} features changed')
        frames[kind] = joblib.load(path)
        guards.update({str(path): digest, str(metadata): file_hash(metadata)})
        if kind == 'alternative':
            evidence = meta['input_hashes']
    cutoff = pd.Timestamp(frames['demand'].attrs['observation_cutoff'])
    if (cutoff != pd.Timestamp(frames['alternative'].attrs['observation_cutoff'])
            or not all(frame.attrs['labels_fully_matured_only'] for frame in frames.values())):
        raise ValueError('Need matured historical labels from a common cutoff')
    target = parent / 'inputs' / 'target'
    sources = {origin: parent / 'inputs' / origin for origin in DEVELOPMENT_ORIGINS}
    related = {str(p) for folder in (*sources.values(), target) for p in folder.iterdir() if p.is_file()}
    context = {}
    for name in ('semantic_features.csv', 'semantic_manifest.json', 'master_venue.csv',
                 'master_tour.csv', 'master_artist.csv'):
        path, = (parent / 'frozen_context').glob('*_' + name)
        context[name] = path
    if {name for name in evidence if Path(name).parent in (target, *sources.values())} != related:
        raise ValueError('Historical snapshot files are missing or have extra additions')
    for name in related | {str(p) for p in context.values()}:
        if file_hash(name) != evidence[name]:
            raise ValueError(f'Historical label evidence changed: {name}')
        guards[name] = evidence[name]
    code = [Path(__file__), manifest, HERE / 'observation.py', HERE / 'alternative_labels.py',
            HERE / 'alternative_horizon_candidate.py', HERE / 'snapshot_inputs.py',
            HERE / 'evidence_jsonl.py', HERE / 'fit_first_common.py', HERE / 'buy_joint_cost_candidate.py',
            HERE / 'buy_aligned_candidate.py', DECISION / 'buy_timing_model/config.py',
            DECISION / 'buy_timing_model/decision.py', DECISION / MODEL_DIRS['alternative'] / 'data_loader.py',
            DECISION / MODEL_DIRS['alternative'] / 'config.py']
    guards.update({str(p): file_hash(p) for p in code})
    original = base_pair(d, a, frames['demand']).reset_index(drop=True)
    if set(original.origin) != DEVELOPMENT_ORIGINS:
        raise ValueError('Unexpected historical forecast scopes')
    contract = {'inputs': guards, 'cutoff': str(cutoff), 'learning_target': 'first_vs_hindsight'}
    out = HERE / 'artifacts' / 'first_offer_policy' / fingerprint('first_offer_policy', contract)[:20]
    paths = {k: out / (k + '.joblib') for k in ('timing', 'first_trained', 'best_trained')}
    fit_path = out / 'fit.json'
    if fit_path.exists():
        record = read_json(fit_path)
        if record['contract'] != contract or any(file_hash(p) != record['hashes'][k] for k, p in paths.items()):
            raise ValueError('Frozen first-offer training artifacts changed')
        models = {k: joblib.load(p) for k, p in paths.items() if k != 'timing'}
    else:
        timing = reconstruct(frames['alternative'], original, sources, target, context, cutoff)
        first = supervised_target(original, timing)
        pd.testing.assert_frame_equal(features(first), features(original), check_exact=True)
        training_known = original.true_state.ge(0) & original.true_alternative.ge(0)
        print(f'Fitting on {int(training_known.sum()):,} shared confirmed historical pairs', flush=True)
        models = {'first_trained': fit(first, cutoff), 'best_trained': fit(original, cutoff)}
        if any(file_hash(p) != value for p, value in guards.items()):
            raise ValueError('Historical inputs changed during fitting')
        out.mkdir(parents=True, exist_ok=True)
        atomic_joblib(timing, paths['timing'])
        for key, payload in models.items():
            atomic_joblib(payload, paths[key])
        atomic_json(fit_path, {'contract': contract, 'hashes': {k: file_hash(p) for k, p in paths.items()},
                    'rows': int(training_known.sum()), 'mean_training_savings': {
                        'first': float(first.loc[training_known, 'potential_savings'].mean()),
                        'best': float(original.loc[training_known, 'potential_savings'].mean())}})
    # Outcome values for evaluation are never loaded before candidate freeze.
    for folder in replay_folders:
        receipt_path = folder / 'report.json'
        receipt_sha = file_hash(receipt_path)
        receipt = read_json(receipt_path)
        timed = folder / 'outcomes.joblib'
        hashes = receipt['contract']['inputs']
        matches = [Path(p).parent for p in hashes if Path(p).name == 'holdout_verification.json']
        if len(matches) != 1 or receipt['status'] != 'diagnostic_not_promoted' or file_hash(timed) != receipt['outcomes_sha256']:
            raise ValueError('First-offer holdout receipt/evidence is invalid')
        scope, = matches
        d, dr, dg = validate_holdout(scope, 'demand')
        a, ar, ag = validate_holdout(scope, 'alternative')
        dates = (dr['origin_jst'], dr['target_jst'])
        if (dates != (ar['origin_jst'], ar['target_jst'])
                or dates != (receipt['contract']['origin_jst'], receipt['contract']['target_jst'])
                or cutoff >= pd.Timestamp(dates[0])
                or any(hashes.get(k) != v for k, v in {**dg, **ag}.items())):
            raise ValueError('Outcome holdout overlaps historical training or disagrees with replay')
        context = d.loc[d.recipe.eq('multiclass') & d.horizon_days.eq(min(HORIZONS))]
        evaluation = base_pair(d, a, context).reset_index(drop=True)
        evidence = joblib.load(timed)
        paired = evaluation.merge(evidence[KEYS + ['true_state']], on=KEYS, validate='one_to_one',
                                  how='left', suffixes=('', '_replay'))
        if not paired.true_state.eq(paired.true_state_replay).all():
            raise ValueError('Evaluation demand labels differ')
        scored, actions = score_pair(evaluation, supervised_target(evaluation, evidence), models)
        if (file_hash(receipt_path) != receipt_sha or file_hash(timed) != receipt['outcomes_sha256']
                or any(file_hash(p) != digest for p, digest in {**dg, **ag}.items())):
            raise ValueError('Holdout inputs changed during policy evaluation')
        ev = out / 'evaluation' / folder.name
        ev.mkdir(parents=True, exist_ok=True)
        path = ev / 'actions.joblib'
        atomic_joblib(actions, path)
        atomic_json(ev / 'report.json', {'status': 'diagnostic_not_promoted', 'fit': str(fit_path),
                    'holdout_receipt_sha256': receipt_sha, 'origin_jst': dates[0],
                    'target_jst': dates[1], 'actions_sha256': file_hash(path), 'horizons': scored,
                    'actual_purchase_execution_observed': False})
        print(ev / 'report.json', flush=True)
    return fit_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('demand', 'alternative', 'prepared'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--replay', required=True, action='append', type=Path)
    args = parser.parse_args()
    print(run(args.demand.resolve(), args.alternative.resolve(), args.prepared.resolve(),
              [p.resolve() for p in args.replay]))
