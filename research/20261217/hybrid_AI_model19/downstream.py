"""Matched chronological price/semantic/manual/market ablations for both heads."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from bridge_match import FEATURES, attach, checked_bridge
from registration import ROOT, BASELINE, read, read_registration, sha

VALIDATION = ROOT/'decision_support_models/future_validation'
HORIZONS = (1, 3, 5, 7)
RECIPE_NAMES = ('core_no_price', 'crossfit_price', 'no_qwen', 'no_market', 'manual_replay')
MANUAL = {'base_price', 'capacity', 'seat_rule', 'total_stages', 'fc_members'}
LEGACY_PRICE = {'fair_price', 'price_to_fair', 'fair_discount_pct'}
COMPACT = {'n_estimators': 140, 'num_leaves': 11, 'max_depth': 4,
           'learning_rate': .045, 'min_child_samples': 60, 'reg_lambda': 5.}
BASE_KEYS = ['ticket_id', 'event_id', 'landmark_at', 'duplicate_group', 'semantic_text_hash']
SUMMARY_MIN_BYTES = 16 << 20
WEIGHT_MIN_BYTES = 256 << 20


def schema(numeric, categorical, recipe):
    if recipe not in RECIPE_NAMES:
        raise ValueError('Unknown ablation')
    omit = LEGACY_PRICE | (MANUAL if recipe != 'manual_replay' else set())
    if recipe == 'no_qwen':
        omit |= {c for c in numeric+categorical if c.startswith('semantic_')}
    if recipe == 'no_market':
        omit |= {c for c in numeric+categorical
                 if c.startswith(('market_', 'price_to_market_', 'price_to_prior_'))}
    n = [c for c in numeric if c not in omit]
    c = [c for c in categorical if c not in omit]
    if recipe == 'crossfit_price':
        n += list(FEATURES)
    if (set(n+c) & LEGACY_PRICE or len(set(n+c)) != len(n+c)
            or any(k.startswith(('state_', 'alternative_', 'potential_savings_')) for k in n+c)):
        raise ValueError('Unsafe or duplicated downstream feature')
    return n, c


def time_ready(frame, end):
    return frame.loc[frame.market_reference_oof.notna() & frame.price.gt(0) & frame.landmark_at.lt(end)].copy()


def calibration(y, prob, positive):
    binary = (y == positive).astype(float)
    p = prob[:, positive]
    cuts = np.minimum((10*p).astype(int), 9)
    bins = []
    for i in range(10):
        mask = cuts == i
        if mask.any():
            bins.append({'bin': i, 'n': int(mask.sum()),
                         'predicted_rate': float(p[mask].mean()), 'observed_rate': float(binary[mask].mean())})
    return {'ece': sum(r['n']*abs(r['predicted_rate']-r['observed_rate']) for r in bins)/len(y),
            'bins': bins}


def score(frame, kind, p):
    prefix = 'state' if kind == 'demand' else 'alternative'
    width = 3 if kind == 'demand' else 2
    result = {}
    for i, h in enumerate(HORIZONS):
        y = frame[f'{prefix}_{h}d'].to_numpy(int)
        valid = y >= 0
        true = y[valid]
        prob = p[:, i, :] if kind == 'demand' else np.column_stack([1-p[:, i], p[:, i]])
        seen = prob[valid]
        item = {'known': int(valid.sum()), 'unknown': int((~valid).sum()),
                'events': int(frame.loc[valid, 'event_id'].nunique()),
                'class_counts': {str(k): int((true == k).sum()) for k in range(width)}}
        if valid.any():
            item.update(log_loss=float(log_loss(true, seen, labels=np.arange(width))),
                        brier=float(np.square(np.eye(width)[true]-seen).mean()),
                        ap=float(average_precision_score(true==1, seen[:, 1])) if np.unique(true==1).size==2 else None,
                        calibration=calibration(true, seen, 1))
        result[str(h)] = item
    return result


def pool_alt(train, cols, names):
    pieces = []
    for d, name in zip(HORIZONS, names):
        part = train.loc[train[name].ge(0), cols+[name]].rename(columns={name: 'outcome'})
        if set(part.outcome) != {0, 1}:
            raise ValueError(f'{d}-day alternative training lacks both observed classes')
        pieces.append(part.assign(end_day=d, sample_weight=1./len(part)))
    return pd.concat(pieces, ignore_index=True)


def fit_one(train, kind, n, c, threads):
    from modeling import make_pipeline
    from pooled_demand_hazard import interval_training
    from train_decision_refresh import names
    cols = n+c
    if kind == 'demand':
        extra = ['interval_start_day', 'interval_end_day']
        x, _ = interval_training(train, cols)
        weights = 1 / x.interval_end_day.map(x.interval_end_day.value_counts())
        y = x.interval_target
    else:
        extra = ['end_day']
        x = pool_alt(train, cols, names(kind))
        weights, y = x.sample_weight, x.outcome
    model = make_pipeline(n+extra, c)
    model.set_params(**{f'model__{k}': v for k, v in COMPACT.items()}, model__n_jobs=threads)
    model.fit(x[cols+extra], y.astype(int), model__sample_weight=weights/weights.mean())
    return {'model': model, 'feature_columns': cols, 'kind': kind}


def forecast(bundle, frame):
    from pooled_demand_hazard import cumulative
    x = frame[bundle['feature_columns']]
    model = bundle['model']
    prepare, estimator = model.named_steps['prepare'], model.named_steps['model']
    demand = bundle['kind'] == 'demand'
    values = []
    for i, h in enumerate(HORIZONS):
        data = (x.assign(interval_start_day=HORIZONS[i-1] if i else 0, interval_end_day=h)
                if demand else x.assign(end_day=h))
        q = estimator.booster_.predict(prepare.transform(data), num_threads=estimator.n_jobs)
        values.append(q)
    risks = np.stack(values, axis=1)
    p = cumulative(risks) if demand else np.maximum.accumulate(risks, axis=1)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Invalid downstream probabilities')
    return p


def fit_for_replay(priors, validation, anchor, kind, mapping):
    from train_decision_refresh import matured, remove_overlap
    available = [matured(f, kind, anchor, end) for f, end in priors if end < anchor]
    if not available:
        raise ValueError('No labels confirmed before this forecast origin')
    prior = pd.concat(available, ignore_index=True)
    prior = time_ready(prior, anchor)
    prior, purged = remove_overlap(prior, validation, mapping)
    if prior.duplicated(BASE_KEYS[:3]).any():
        raise ValueError('Duplicate supervised rows in the development fit')
    return prior, purged


def free_at(path):
    parent = Path(path).resolve()
    while not parent.exists():
        parent = parent.parent
    return shutil.disk_usage(parent).free


def run(kind, prepared, bundle, bridge, packs, output, threads, save_weights):
    model_dir = ROOT/'decision_support_models'/('demand_state_model' if kind == 'demand' else 'alternative_arrival_model')
    sys.path[:0] = [str(model_dir), str(VALIDATION)]
    from train_decision_refresh import (archived_arrays, guard_bundle, load_pack, matured, names,
                                        old_feature_schema, patch_manual)
    from snapshot_inputs import pair_identities
    registration = read_registration()
    base = ROOT/BASELINE[f'{kind}_comparators']
    n, c = old_feature_schema(joblib.load(base), kind)
    old_path = prepared/f'{kind}_observed.joblib'
    meta = read(old_path.with_suffix('.manifest.json'))
    if meta['frame_sha256'] != sha(old_path):
        raise ValueError('Archived label/feature checksum mismatch')
    if free_at(output) < (WEIGHT_MIN_BYTES if save_weights else SUMMARY_MIN_BYTES):
        raise OSError('Insufficient space for requested outputs; no fitting started')
    old = joblib.load(old_path)
    old_end = pd.Timestamp(old.attrs['observation_cutoff'])
    manual, manual_meta = guard_bundle(bundle)
    old = patch_manual(old, manual)
    reference = checked_bridge(bridge)
    prior = [(attach(old, reference), old_end)]
    windows, timing, audited_ids = [], {}, []
    used_paths = [old_path, old_path.with_suffix('.manifest.json'), base, bridge/'report.json',
                  bridge/'temporal_forecasts.joblib', bundle/'report.json', Path(__file__),
                  *(bundle/f'master_{k}.csv' for k in ('artist','tour','venue'))]
    for folder in packs:
        used_paths += [folder/'features.joblib', folder/'report.json']
    for p in ('modeling.py','config.py','features.py'):
        used_paths.append(model_dir/p)
    used_paths += [VALIDATION/p for p in ('train_decision_refresh.py','snapshot_inputs.py','pooled_demand_hazard.py')]
    used_paths.append(Path(__file__).with_name('bridge_match.py'))
    guards = {str(p): sha(p) for p in used_paths}
    if not packs:
        raise ValueError('Supply historical evaluation packs in chronological order')
    for folder in packs:
        full, info, end, evidence = load_pack(folder, kind)
        anchor = pd.Timestamp(info['contract']['start_jst'])
        if windows and pd.Timestamp(windows[-1]['origin_jst']) >= anchor:
            raise ValueError('Replay packs must be supplied in ascending time order')
        if info['contract']['manual_capture'] != manual_meta['feature_capture_jst']:
            raise ValueError('Replay packs use another manual version')
        f = attach(full, reference)
        y = time_ready(f, anchor + pd.Timedelta(seconds=1))
        audited_ids.extend(evidence)
        mapping = pair_identities(list(dict.fromkeys(audited_ids)))
        train, purged = fit_for_replay(prior, y, anchor, kind, mapping)
        print(f'{kind} {anchor}: earlier eligible {len(train):,}, eval {len(y):,}/{len(full):,}', flush=True)
        metrics = {r: score(y, kind, risk) for r, risk in archived_arrays(y, info, kind).items()}
        for recipe in RECIPE_NAMES:
            a, b = schema(n, c, recipe)
            start = time.perf_counter()
            result = fit_one(train, kind, a, b, threads)
            train_sec = time.perf_counter() - start
            start = time.perf_counter()
            p = forecast(result, y)
            forecast_sec = time.perf_counter() - start
            timing.setdefault(recipe, []).append({'origin': str(anchor), 'train_seconds': train_sec,
                         'forecast_seconds': forecast_sec, 'raw_features': len(a)+len(b), 'rows': len(y)})
            metrics[recipe] = score(y, kind, p)
            print(f' {recipe}: {train_sec:.1f}s fit; {forecast_sec:.3f}s warm prediction', flush=True)
        windows.append({'origin_jst': str(anchor), 'observed_end_jst': str(end), 'training_rows': len(train),
                        'purged_rows': purged, 'full_rows': len(full), 'shared_rows': len(y), 'score': metrics})
        prior.append((f, end))
    spec = {'kind': kind, 'verified_protocol': registration['inputs']['protocol_sha256'],
            'manual_capture': manual_meta['feature_capture_jst'], 'fit_settings': COMPACT, 'threads': threads,
            'inputs': guards, 'save_weights': bool(save_weights)}
    if any(sha(Path(p))!=h for p,h in guards.items()):
        raise ValueError('Inputs changed during development tests')
    key = __import__('hashlib').sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
    if free_at(output) < (WEIGHT_MIN_BYTES if save_weights else SUMMARY_MIN_BYTES):
        raise OSError('Insufficient space to persist this run')
    output.mkdir(parents=True, exist_ok=True)
    dest = output/key
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(prefix='compact_', dir=output) as tmp:
        staged = Path(tmp)/'result'
        staged.mkdir()
        if save_weights:
            period_end = max(t for _,t in prior)
            final = pd.concat([matured(f, kind, period_end, t) for f,t in prior], ignore_index=True)
            final = time_ready(final, period_end+pd.Timedelta(seconds=1))
            fitted = {r: fit_one(final, kind, *schema(n,c,r), threads)
                      for r in ('core_no_price','crossfit_price')}
            joblib.dump(fitted, staged/'candidates.joblib', compress=3)
            copy = joblib.load(staged/'candidates.joblib')
            for r in fitted:
                np.testing.assert_array_equal(forecast(fitted[r], final.iloc[:20]), forecast(copy[r], final.iloc[:20]))
        buffered = {'status': 'development_diagnostic_only', 'contract': spec, 'windows': windows,
                    'timing': timing, 'scope': 'all recipes on one paired evidence-linked cohort',
                    'outputs': {p.name: sha(p) for p in staged.iterdir()}}
        (staged/'report.json').write_text(json.dumps(buffered, indent=2, allow_nan=False), encoding='utf-8')
        staged.rename(dest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('demand','alternative'), required=True)
    for name in ('prepared','bridge','bundle','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--pack', action='append', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--save-weights', action='store_true')
    a = parser.parse_args()
    print(run(a.kind, a.prepared.resolve(), a.bundle.resolve(), a.bridge.resolve(),
              [p.resolve() for p in a.pack], a.output.resolve(), a.threads, a.save_weights))
