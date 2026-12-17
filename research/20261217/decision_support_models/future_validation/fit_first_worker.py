"""Isolated model-local fits from mature observations and group crossfit scores."""
import argparse
import json
import os
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from fit_first_common import HORIZONS, METHOD, group_splits, cohort_audit
from progress import atomic_json
from stage_cache import file_hash

BASE = Path(__file__).resolve().parents[1]
DIRECTORIES = {'demand': 'demand_state_model', 'alternative': 'alternative_arrival_model',
               'buy': 'buy_timing_model'}


def require_isolated_root():
    root = os.environ.get('DECISION_ARTIFACT_ROOT')
    if not root:
        raise ValueError('This training worker requires an isolated DECISION_ARTIFACT_ROOT')
    root = Path(root).resolve()
    if any(root == (BASE / d / 'artifacts').resolve() or root == BASE.resolve()
           or root == BASE.parent.resolve() for d in DIRECTORIES.values()):
        raise ValueError('Cannot write production artifacts with this training worker')


def atomic_joblib(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        joblib.dump(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fit_predictions(frame, kind, cutoff, fingerprint):
    from config import ARTIFACT_DIR, PIPELINE_VERSION
    from features import feature_profiles
    from modeling import make_pipeline, enforce_monotonic_horizons
    from train import _fit_with_heartbeat
    if kind == 'demand':
        from modeling import aligned_probabilities as predict
        from modeling import probability_metrics as metrics
    else:
        from modeling import predict_positive_probability as predict, metrics
    audit = cohort_audit(frame, kind)
    if not audit['ok']:
        raise ValueError('Mature-cohort/group audit failed: ' + json.dumps(audit, ensure_ascii=False))
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = {'pipeline_version': PIPELINE_VERSION, 'training_method': METHOD,
              'observation_cutoff': str(cutoff), 'supported_horizons': list(HORIZONS),
              'feature_profile': 'semantic', 'future_evaluation_status': 'pending',
              'metric_scope': 'group_crossfit_diagnostic_not_future_test',
              'calibration': 'identity; no label-fitted calibration of policy input rows',
              'training_frame_fingerprint': fingerprint, 'horizons': {}}
    models, selected, parts = {}, {}, []
    for h in HORIZONS:
        target = f'{"state" if kind == "demand" else "alternative"}_{h}d'
        eligible = frame[frame[target].ge(0)].reset_index(drop=True)
        numeric, categorical = feature_profiles(eligible)['semantic']
        names = numeric + categorical
        params = {'num_classes': 3} if kind == 'demand' else {}
        for fold, ti, vi in group_splits(eligible, target, (0, 1, 2) if kind == 'demand' else (0, 1)):
            training, validation = eligible.iloc[ti], eligible.iloc[vi]
            checkpoint = ARTIFACT_DIR / f'crossfit_{h}d_{fold}.joblib'
            checkpoint_hash = checkpoint.with_suffix('.sha256')
            valid_checkpoint = (checkpoint.is_file() and checkpoint_hash.is_file()
                                and file_hash(checkpoint) == checkpoint_hash.read_text(encoding='utf-8').strip())
            cache = joblib.load(checkpoint) if valid_checkpoint else None
            # This folder is already keyed by input, code and runtime. An
            # additional frame fingerprint prevents accidental manual reuse.
            if cache and cache.get('fingerprint') == fingerprint:
                model = cache['model']
                print(f'[REUSE] {kind} {h}d group fold {fold}', flush=True)
            else:
                model = make_pipeline(numeric, categorical, **params)
                _fit_with_heartbeat(model, training[names], training[target].astype(int),
                                    f'{kind} {h}d group fold {fold}')
                atomic_joblib({'fingerprint': fingerprint, 'model': model}, checkpoint)
                # Publish the marker only after the atomic model save; an
                # interrupted/corrupt checkpoint is recomputed, never reused.
                marker = checkpoint_hash.with_suffix('.sha256.tmp')
                marker.write_text(file_hash(checkpoint), encoding='utf-8')
                os.replace(marker, checkpoint_hash)
            out = validation[[c for c in ['ticket_id', 'event_id', 'landmark_at', 'price',
                                           'fair_price', 'market_price_median'] if c in validation]].copy()
            out['fold'], out['horizon_days'] = fold, h
            out['prediction_basis'] = 'group_crossfit'
            probability = predict(model, validation[names])
            if kind == 'demand':
                out['true_state'] = validation[target].to_numpy(int)
                out[['p_active', 'p_sold', 'p_deleted']] = probability
            else:
                out['true_alternative'] = validation[target].to_numpy(int)
                out['p_alternative'] = probability
                out[f'potential_savings_{h}d'] = validation[f'potential_savings_{h}d'].to_numpy(float)
            parts.append(out)
        final = make_pipeline(numeric, categorical, **params)
        _fit_with_heartbeat(final, eligible[names], eligible[target].astype(int), f'{kind} {h}d full fit')
        models[str(h)] = final
        selected[str(h)] = {'profile': 'semantic', 'numeric': numeric, 'categorical': categorical}
        item = dict(audit['horizons'][str(h)])
        item.pop('planned_keys', None)
        item['feature_count'] = len(names)
        report['horizons'][str(h)] = item
    oof = enforce_monotonic_horizons(pd.concat(parts, ignore_index=True))
    for h in HORIZONS:
        part = oof[oof.horizon_days.eq(h)]
        y = part['true_state' if kind == 'demand' else 'true_alternative'].to_numpy(int)
        p = (part[['p_active', 'p_sold', 'p_deleted']].to_numpy(float) if kind == 'demand'
             else part.p_alternative.to_numpy(float))
        report['horizons'][str(h)]['crossfit_diagnostic'] = metrics(y, p)
    payload = {'pipeline_version': PIPELINE_VERSION, 'training_method': METHOD,
               'snapshot_dir': frame.attrs['snapshot_dir'], 'observation_cutoff': str(cutoff),
               'training_frame_fingerprint': fingerprint, 'supported_horizons': list(HORIZONS),
               'selected_features': selected, 'models': models}
    if kind == 'demand':
        payload['temperatures'] = {str(h): 1.0 for h in HORIZONS}
    else:
        payload['calibrators'] = {str(h): None for h in HORIZONS}
    atomic_joblib(payload, ARTIFACT_DIR / ('demand_state.joblib' if kind == 'demand' else 'alternative_arrival.joblib'))
    temporary = ARTIFACT_DIR / 'oof_predictions.csv.tmp'
    try:
        oof.to_csv(temporary, index=False)
        os.replace(temporary, ARTIFACT_DIR / 'oof_predictions.csv')
    finally:
        temporary.unlink(missing_ok=True)
    atomic_json(ARTIFACT_DIR / 'training_report.json', report)
    atomic_json(ARTIFACT_DIR / 'evaluation.json', report)
    return report


def fit_policy():
    from config import ARTIFACT_DIR, DEMAND_OOF, ALTERNATIVE_OOF, PIPELINE_VERSION, PROFILES
    from data_loader import load_oof
    from train_policy import _candidates, _mean_regret
    from decision import apply_policy, summarize
    # Policy training inputs are group-excluded scores, not full-fit predictions.
    for path in [DEMAND_OOF, ALTERNATIVE_OOF]:
        raw = pd.read_csv(path)
        if 'prediction_basis' not in raw or not raw.prediction_basis.eq('group_crossfit').all():
            raise ValueError('Fit-first policy requires group-crossfit inputs')
    frame = load_oof(DEMAND_OOF, ALTERNATIVE_OOF)
    if set(frame.horizon_days.unique()) != set(HORIZONS):
        raise ValueError('Policy requires mature aligned rows for all four horizons')
    selected, reports = {}, {}
    for name, profile in PROFILES.items():
        selected[name], reports[name] = {}, {}
        for h in HORIZONS:
            part = frame[frame.horizon_days.eq(h)]
            if not np.isfinite(part.potential_savings.to_numpy(float)).all():
                raise ValueError('Non-finite policy outcome savings')
            best = min(_candidates(), key=lambda candidate: _mean_regret(part, candidate, profile))
            selected[name][str(h)] = best
            reports[name][str(h)] = {'rows': len(part), 'policy': best,
                                     'training_diagnostic': summarize(apply_policy(part, best), profile)}
            print(f'[buy] {name} {h}d selected from {len(part):,} group-crossfit rows', flush=True)
    payload = {'pipeline_version': PIPELINE_VERSION, 'training_method': METHOD,
               'supported_horizons': list(HORIZONS), 'profiles': selected}
    report = {**payload, 'profiles': reports, 'future_evaluation_status': 'pending',
              'metric_scope': 'policy_training_diagnostic_not_future_test'}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_json(ARTIFACT_DIR / 'policy.json', payload)
    atomic_json(ARTIFACT_DIR / 'training_report.json', report)
    atomic_json(ARTIFACT_DIR / 'evaluation.json', report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=DIRECTORIES, required=True)
    p.add_argument('--frame', type=Path)
    p.add_argument('--audit-output', type=Path)
    args = p.parse_args(argv)
    sys.path.insert(0, str(BASE / DIRECTORIES[args.kind]))
    if args.kind != 'buy':
        from observed_training import load_observed_frame
        frame, cutoff, fingerprint, _ = load_observed_frame(args.frame, require_ready=False)
        if args.audit_output:
            atomic_json(args.audit_output, cohort_audit(frame, args.kind))
            return
    require_isolated_root()
    report = fit_policy() if args.kind == 'buy' else fit_predictions(frame, args.kind, cutoff, fingerprint)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
