"""Train a competing-risk demand candidate on confirmed historical intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from demand_observations import ActiveObservationIndex
from demand_rank_candidate import (EXCLUDED, HERE, MODEL_DIR, ORIGINS, eligible_training, logical_key,
                                   predict as pipeline_probability, resolve_labels, validate_frame)
from diagnose_demand_projection import PROBABILITIES, horizon_stats
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from observation import coverage_records, read_snapshot, snapshot_end
from progress import atomic_json
from snapshot_inputs import identity_map
from stage_cache import file_hash, fingerprint
from verify_holdout_outputs import KEYS

INTERVAL = ['interval_start_day', 'interval_end_day']
SETTINGS = {'n_estimators': 300, 'num_leaves': 15, 'max_depth': 5,
            'min_child_samples': 60, 'reg_lambda': 3.}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def interval_training(frame, columns):
    """Never equate an unobserved prior state with being active."""
    names = [f'state_{h}d' for h in HORIZONS]
    values = frame[names].to_numpy(int)
    if not np.isin(values, [-1, 0, 1, 2]).all():
        raise ValueError('Invalid snapshot label')
    labels = np.column_stack([np.zeros(len(frame), dtype=int), values])
    terminal = np.zeros(len(frame), dtype=int)
    records, stats = [], {}
    for j, h in enumerate(HORIZONS):
        prior, now = labels[:, j], labels[:, j + 1]
        if ((terminal > 0) & (now >= 0) & (terminal != now)).any():
            raise ValueError('Competing-risk history reverses a confirmed exit')
        terminal = np.where(now > 0, now, terminal)
        known = (prior == 0) & (now >= 0)
        left = HORIZONS[j-1] if j else 0
        part = frame.loc[known, columns].assign(interval_start_day=left, interval_end_day=h,
                                               interval_target=now[known])
        stats[str(h)] = {
            'known_interval_rows': len(part), 'end_known_but_prior_unknown': int(((prior < 0) & (now >= 0)).sum()),
            'excluded_previous_terminal': int((prior > 0).sum()),
            'classes': {str(k): int((now[known] == k).sum()) for k in (0, 1, 2)}}
        if set(now[known]) != {0, 1, 2}:
            raise ValueError(f'Interval {left}–{h}d lacks confirmed classes: {stats[str(h)]["classes"]}')
        records.append(part)
    return pd.concat(records, ignore_index=True), stats


def cumulative(hazard):
    q = np.asarray(hazard, dtype=float)
    if (q.ndim != 3 or q.shape[1:] != (len(HORIZONS), 3) or not np.isfinite(q).all()
            or (q < 0).any() or (q > 1).any() or not np.allclose(q.sum(axis=-1), 1, atol=1e-10, rtol=0)):
        raise ValueError('Invalid conditional 3-state hazards')
    survive = np.cumprod(q[:,:,0], axis=1)
    entering = np.column_stack([np.ones(len(q)), survive[:,:-1]])
    result = np.concatenate([survive[..., None], np.cumsum(entering[..., None]*q[:,:,1:], axis=1)], axis=-1)
    if not np.allclose(result.sum(-1), 1, atol=1e-9, rtol=0):
        raise ValueError('Conditional probabilities did not compose to one')
    return np.clip(result, 0, 1)


def fit_bundle(frame, threads):
    from features import feature_profiles
    from modeling import make_pipeline
    n, c = feature_profiles(frame.drop(columns=list(EXCLUDED.intersection(frame))))['semantic']
    x, audit = interval_training(frame, n+c)
    model = make_pipeline(n+INTERVAL, c)
    classifier = model.named_steps['model']
    model.set_params(model=type(classifier)(**{**classifier.get_params(), **SETTINGS, 'n_jobs': threads}))
    freq = x.interval_end_day.map(x.interval_end_day.value_counts()).to_numpy(float)
    weights = len(x)/(len(HORIZONS)*freq)
    model.fit(x[n+INTERVAL+c], x.interval_target, model__sample_weight=weights)
    return {'features': n+INTERVAL+c, 'estimator': model, 'interval_audit': audit}


def forecast(bundle, frame):
    all_q = []
    for i, day in enumerate(HORIZONS):
        values = frame.assign(interval_start_day=HORIZONS[i-1] if i else 0, interval_end_day=day)
        all_q.append(pipeline_probability((bundle['estimator'],), values[bundle['features']]))
    return cumulative(np.stack(all_q, axis=1))


def past_only(frame, folder, prior, expected):
    links = [pd.read_csv(p / 'identity_links.csv', dtype=str).fillna('') for p in prior]
    aliases = identity_map(links)
    final = read_snapshot(folder, aliases)
    cutoff = snapshot_end(final)
    valid = frame.loc[frame.landmark_at.eq(cutoff)].copy()
    if (valid.empty or str(cutoff) != expected['cutoff']
            or cutoff + pd.Timedelta(days=max(HORIZONS)) > pd.Timestamp(frame.attrs['observation_cutoff'])):
        raise ValueError('Historical candidate evaluation is not identical to the archived replay')
    final = final.set_index('logical_id', verify_integrity=True)
    validation_ids = {logical_key(r.event_id, r.ticket_id, aliases) for r in valid.itertuples()}
    safe_alias = [logical_key(r.event_id, r.ticket_id, aliases) not in validation_ids for r in frame.itertuples()]
    pool = eligible_training(frame.loc[safe_alias], valid, cutoff, min(HORIZONS)).copy()
    pool.attrs = {}
    active = ActiveObservationIndex(coverage_records([folder]), aliases, cutoff=cutoff)
    for h in HORIZONS:
        label = resolve_labels(pool, cutoff, h, final, aliases, active)
        counts = {str(k): int((label == k).sum()) for k in (0, 1, 2)}
        if counts != expected['training'][str(h)]['classes']:
            raise ValueError(f'Endpoint training labels differ from the archived comparison at {h}d')
        pool[f'state_{h}d'] = label
    return pool, valid, str(cutoff)


def score_window(valid, predictions, archived, origin):
    parts = []
    for i, h in enumerate(HORIZONS):
        part = valid[['ticket_id', 'event_id', 'landmark_at']].assign(origin=origin, horizon_days=h,
                    horizon_complete=True, true_state=valid[f'state_{h}d'], recipe='pooled_hazard')
        part[PROBABILITIES] = predictions[:,i,:]
        parts.append(part)
    candidate = pd.concat(parts, ignore_index=True)
    origin_rows = archived.loc[archived.origin.eq(origin) & archived.recipe.isin(
        ['multiclass', 'factorized_shallow', 'constant_prior'])]
    checks = KEYS + ['true_state']
    for recipe, other in origin_rows.groupby('recipe'):
        pd.testing.assert_frame_equal(candidate[checks].sort_values(KEYS).reset_index(drop=True),
                                     other[checks].sort_values(KEYS).reset_index(drop=True))
    if set(origin_rows.recipe) != {'multiclass', 'factorized_shallow', 'constant_prior'}:
        raise ValueError('Missing archived comparison forecasts')
    output = pd.concat([candidate, origin_rows[candidate.columns]], ignore_index=True)
    report = {}
    for (name, h), rows in output.groupby(['recipe', 'horizon_days']):
        report.setdefault(name, {})[str(h)] = horizon_stats(rows, PROBABILITIES)
    return report, output


def run(prepared, archived, threads):
    sys.path.insert(0, str(MODEL_DIR))
    frame_path, prep = prepared / 'demand_observed.joblib', prepared / 'manifest.json'
    manifest = frame_path.with_suffix('.manifest.json')
    info, parent = read(manifest), Path(read(prep)['parent_prepared'])
    path, receipt = archived / 'predictions.joblib', archived / 'report.json'
    old = read(receipt)
    if info['frame_sha256'] != file_hash(frame_path) or old['predictions_sha256'] != file_hash(path):
        raise ValueError('Frozen data or comparison probabilities changed')
    prior = [parent / 'inputs' / f'source_{i}' for i in range(8)]
    anchors = {str(p) for folder in prior[-2:] for p in folder.iterdir() if p.is_file()}
    expected = {n for n in info['input_hashes'] if Path(n).parent in prior[-2:]}
    if anchors != expected:
        raise ValueError('Historical endpoint files differ from their evidence manifest')
    sources = anchors | {str(folder / 'identity_links.csv') for folder in prior}
    guards = {p: file_hash(p) for p in sources}
    if any(info['input_hashes'].get(p) != found for p, found in guards.items()):
        raise ValueError('A certified source read was modified')
    code = [Path(__file__), HERE / 'demand_rank_candidate.py', HERE / 'diagnose_demand_projection.py',
            HERE / 'observation.py', HERE / 'evidence_jsonl.py', HERE / 'demand_observations.py',
            HERE / 'snapshot_inputs.py', HERE / 'fit_first_common.py',
            *[MODEL_DIR / (stem+'.py') for stem in ('modeling','features','config')]]
    guards.update({str(p): file_hash(p) for p in (frame_path, prep, manifest, path, receipt, *code)})
    contract = {'inputs': guards, 'horizons': list(HORIZONS), 'threads': threads, 'tree': SETTINGS,
                'past_scopes': list(ORIGINS), 'november_holdout_used_for_design': False}
    dest = HERE / 'artifacts' / 'pooled_demand_hazard' / fingerprint('pooled_demand_hazard', contract)[:20]
    output, report = dest / 'predictions.joblib', dest / 'report.json'
    if report.is_file():
        saved = read(report)
        if (saved['contract'] != contract or saved['predictions_sha256'] != file_hash(output)
                or any(file_hash(dest / f'{name}.joblib') != digest for name,digest in saved['models_sha256'].items())):
            raise ValueError('Historical competing-risk result has changed')
        return report
    frame, before = joblib.load(frame_path), joblib.load(path)
    validate_frame(frame)
    runs, scores, forecasts = {}, {}, []
    for index, origin, role in zip((6,7), ORIGINS, ('development','held_later')):
        training, valid, cutoff = past_only(frame, prior[index], prior[:index+1], old[role])
        print(f'{origin}: {len(training):,} earlier candidates, {len(valid):,} validation listings', flush=True)
        bundle = fit_bundle(training, threads)
        risks = forecast(bundle, valid)
        result, rows = score_window(valid, risks, before, origin)
        forecasts.append(rows)
        scores[origin] = {'cutoff': cutoff, 'interval_audit': bundle['interval_audit'], 'metrics': result}
        runs[origin] = bundle
    if any(file_hash(p) != sha for p, sha in guards.items()):
        raise ValueError('Historical evidence changed during the experiment')
    dest.mkdir(parents=True, exist_ok=True)
    atomic_joblib(pd.concat(forecasts, ignore_index=True), output)
    model_hashes = {}
    for name, bundle in runs.items():
        model = dest / f'{name}.joblib'
        atomic_joblib(bundle, model)
        model_hashes[name] = file_hash(model)
    atomic_json(report, {'status': 'diagnostic_not_promoted', 'contract': contract, 'scores': scores,
                         'predictions_sha256': file_hash(output), 'models_sha256': model_hashes,
                         'limitations': 'Uses only verified interval endpoints; incomplete observation can bias the '
                                        'conditional risk set. Both October windows are development diagnostics.'})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', required=True, type=Path)
    parser.add_argument('--archived', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=4, choices=range(1,17))
    args = parser.parse_args()
    print(run(args.prepared.resolve(), args.archived.resolve(), args.threads))
