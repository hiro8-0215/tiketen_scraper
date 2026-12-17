"""Refit isolated demand/arrival candidates on dated, confirmed outcomes."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from decision_refresh_frames import BASELINE, LABEL
from demand_rank_candidate import logical_key, make_models, predict
from alternative_horizon_candidate import fit_estimator
from evaluate_frozen_holdout import MODEL_DIRS, predicts, read_json
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from manual_metadata_audit import tables
from manual_features import join_manual_features
from pooled_demand_hazard import cumulative, interval_training, SETTINGS
from progress import atomic_json
from snapshot_inputs import pair_identities
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / 'artifacts'
MANUAL = ('artist', 'tour', 'venue')
MODEL_NAMES = {'demand': ('refit_multiclass', 'refit_factorized', 'pooled_hazard'),
               'alternative': ('refit_independent', 'pooled_shallow')}
WIDE_KEYS = ['ticket_id', 'event_id', 'landmark_at']


def names(kind):
    prefix = 'state' if kind == 'demand' else 'alternative'
    return [f'{prefix}_{h}d' for h in HORIZONS]


def load_pack(folder, kind):
    report, payload = folder/'report.json', folder/'features.joblib'
    meta = read_json(report)
    if (meta['contract']['kind'] != kind or meta['features_sha256'] != file_hash(payload)
            or meta['status'] != 'retrospective_features_no_fit'):
        raise ValueError(f'Cannot verify refreshed features: {folder}')
    guard = meta['contract']['guards'].get(str(HERE/'decision_refresh_frames.py'))
    if guard != file_hash(HERE/'decision_refresh_frames.py'):
        raise ValueError('Prepare decision features with the current schema first')
    frame = joblib.load(payload)
    start, end = (pd.Timestamp(meta['contract'][p]) for p in ('start_jst', 'end_jst'))
    if frame.empty or not frame.landmark_at.eq(start).all() or frame.duplicated(WIDE_KEYS).any():
        raise ValueError(f'Invalid feature cohort at {start}')
    norm = read_json(Path(meta['scope']) / 'normalized_snapshots.json')
    if file_hash(Path(meta['scope']) / 'normalized_snapshots.json') != meta['contract']['guards'][
            str(Path(meta['scope'])/'normalized_snapshots.json')]:
        raise ValueError('Normalized snapshot references changed after feature extraction')
    return frame, meta, end, [Path(norm[x]) for x in ('source', 'target')]


def matured(frame, kind, observation_cutoff, available_at):
    result = frame.copy()
    eligible = np.zeros(len(frame), dtype=bool)
    for h, column in zip(HORIZONS, names(kind)):
        if not result[column].isin([-1, 0, 1, 2] if kind == 'demand' else [-1, 0, 1]).all():
            raise ValueError(f'Invalid observed label in {column}')
        seen = (result.landmark_at + pd.Timedelta(days=h)).le(observation_cutoff)
        if available_at > observation_cutoff:
            seen[:] = False
        result.loc[~seen, column] = -1
        eligible |= result[column].ge(0).to_numpy()
    result.attrs = {}
    return result.loc[eligible].copy()


def remove_overlap(frame, valid, mapping):
    def logical(f):
        return {logical_key(e, t, mapping) for e, t in zip(f.event_id, f.ticket_id)}
    valid_ids = logical(valid)
    prior_ids = [logical_key(e, t, mapping) for e, t in zip(frame.event_id, frame.ticket_id)]
    overlap = (pd.Series(prior_ids, index=frame.index).isin(valid_ids)
               | frame.duplicate_group.isin(valid.duplicate_group)
               | frame.semantic_text_hash.isin(valid.semantic_text_hash))
    return frame.loc[~overlap].copy(), int(overlap.sum())


def old_feature_schema(payload, kind):
    source = payload[BASELINE[kind]]
    estimator = source['estimators'][str(HORIZONS[0])]
    if isinstance(estimator, tuple):
        estimator = estimator[0]
    schema = {name: list(cols) for name, _, cols in estimator.named_steps['prepare'].transformers_
              if name in ('numeric', 'categorical')}
    n, c = schema['numeric'], schema['categorical']
    if n + c != source['features'] or len(set(n+c)) != len(n+c):
        raise ValueError('Original feature contract cannot be reconstructed')
    return n, c


def patch_manual(old_frame, masters):
    columns = ['base_price', 'capacity', 'seat_rule', 'total_stages', 'fc_members']
    f = join_manual_features(old_frame[WIDE_KEYS + ['venue', 'group_slug']], masters)
    if not f[WIDE_KEYS].reset_index(drop=True).equals(old_frame[WIDE_KEYS].reset_index(drop=True)):
        raise ValueError('Manual join changed the archived training row order')
    return old_frame.assign(**{c: f[c].to_numpy() for c in columns})


def fit_all(train, kind, numeric, categorical, threads):
    from modeling import make_pipeline
    cols = numeric + categorical
    output = {k: {'features': cols, 'estimators': {}} for k in MODEL_NAMES[kind]}
    label_names = names(kind)
    parts = []
    for h, col in zip(HORIZONS, label_names):
        known = train[col].ge(0)
        x, y = train.loc[known, cols], train.loc[known, col].astype(int)
        expected = {0, 1, 2} if kind == 'demand' else {0, 1}
        if set(y.unique()) != expected:
            raise ValueError(f'{kind} {h}d lacks observed classes')
        print(f'{kind} {h}d: {y.value_counts().sort_index().to_dict()}', flush=True)
        if kind == 'demand':
            for name, recipe in [('refit_multiclass', 'multiclass'),
                                 ('refit_factorized', 'factorized_shallow')]:
                output[name]['estimators'][str(h)] = make_models(recipe, numeric, categorical, x, y.to_numpy(), threads)
        else:
            output['refit_independent']['estimators'][str(h)] = fit_estimator(numeric, categorical, x, y, threads)
            parts.append((x.assign(prediction_horizon=h), y))
    if kind == 'demand':
        intervals, audit = interval_training(train, cols)
        extra = ['interval_start_day', 'interval_end_day']
        pipe = make_pipeline(numeric + extra, categorical)
        pipe.set_params(**{f'model__{k}': v for k, v in SETTINGS.items()}, model__n_jobs=threads)
        freq = intervals.interval_end_day.map(intervals.interval_end_day.value_counts())
        weights = len(intervals) / (len(HORIZONS) * freq)
        pipe.fit(intervals[cols+extra], intervals.interval_target, model__sample_weight=weights)
        output['pooled_hazard'].update(estimator=pipe, interval_audit=audit)
    else:
        x = pd.concat([f for f, _ in parts], ignore_index=True)
        y = pd.concat([v for _, v in parts], ignore_index=True)
        weights = np.concatenate([np.full(len(v), len(y)/(len(HORIZONS)*len(v))) for _, v in parts])
        output['pooled_shallow']['estimators']['joint'] = fit_estimator(
            numeric + ['prediction_horizon'], categorical, x, y, threads, shallow=True, weights=weights)
    return output


def forecast(models, valid, kind):
    standard = {k: v for k, v in models.items() if k != 'pooled_hazard'}
    values = predicts(kind, valid, standard, HORIZONS)
    if 'pooled_hazard' in models:
        bundle = models['pooled_hazard']
        risks = [predict((bundle['estimator'],), valid[bundle['features']].assign(
            interval_start_day=HORIZONS[i-1] if i else 0, interval_end_day=h))
            for i, h in enumerate(HORIZONS)]
        values['pooled_hazard'] = cumulative(np.stack(risks, axis=1))
    for k, prob in values.items():
        if (not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any()
                or (kind == 'demand' and not np.allclose(prob.sum(2), 1))):
            raise ValueError(f'Invalid probabilities from {k}')
        cumulative_prob = prob[:, :, 1:] if kind == 'demand' else prob
        if (np.diff(cumulative_prob, axis=1) < -1e-9).any():
            raise ValueError(f'Invalid cumulative probabilities from {k}')
    return values


def score_forecasts(valid, risks, kind):
    parts, result = [], {}
    label_cols = names(kind)
    other = ['price', 'market_price_q25', 'fair_price'] if kind == 'demand' else ['price']
    for recipe, p in risks.items():
        scores = result.setdefault(recipe, {})
        for i, h in enumerate(HORIZONS):
            dest = valid[WIDE_KEYS+other].assign(origin='heldout_november', recipe=recipe, horizon_days=h,
                                                 **{LABEL[kind]: valid[label_cols[i]]})
            if kind == 'demand':
                dest[['p_active', 'p_sold', 'p_deleted']] = p[:, i, :]
                probabilities = p[:, i, :]
                positive = 1
            else:
                dest['p_alternative'] = p[:, i]
                dest['potential_savings'] = valid[f'potential_savings_{h}d']
                probabilities = np.column_stack([1-p[:, i], p[:, i]])
                positive = 1
            y = valid[label_cols[i]].to_numpy(int)
            known = y >= 0
            item = {'known': int(known.sum()), 'unknown': int((~known).sum()),
                    'events': int(valid.loc[known, 'event_id'].nunique()),
                    'class_counts': {str(k): int((y == k).sum()) for k in range(probabilities.shape[1])}}
            if known.any():
                actual, pred = y[known], probabilities[known]
                item.update(log_loss=float(log_loss(actual, pred, labels=np.arange(pred.shape[1]))),
                            brier=float(np.mean((np.eye(pred.shape[1])[actual] - pred)**2)),
                            positive_ap=float(average_precision_score(actual == positive, pred[:, positive]))
                            if len(np.unique(actual == positive)) > 1 else None)
            scores[str(h)] = item
            parts.append(dest)
    return result, pd.concat(parts, ignore_index=True)


def archived_arrays(valid, meta, kind):
    original = Path(meta['scope'])/f'{kind}_holdout_predictions.joblib'
    if file_hash(original) != meta['contract']['guards'][str(original)]:
        raise ValueError('Archived baseline predictions changed')
    archive = joblib.load(original)
    keys = pd.MultiIndex.from_frame(valid[WIDE_KEYS])
    values = {}
    for recipe, f in archive.groupby('recipe'):
        by_h = []
        for i, h in enumerate(HORIZONS):
            aligned = f.loc[f.horizon_days.eq(h)].set_index(WIDE_KEYS, verify_integrity=True).loc[keys]
            if not np.array_equal(aligned[LABEL[kind]], valid[names(kind)[i]]):
                raise ValueError('Archived baseline label differs on the test cohort')
            by_h.append(aligned[['p_active', 'p_sold', 'p_deleted']].to_numpy(float) if kind == 'demand'
                        else aligned.p_alternative.to_numpy(float))
        values['archived_'+recipe] = np.stack(by_h, axis=1)
    return values


def guard_bundle(bundle):
    m = read_json(bundle/'report.json')
    raw = {k: (bundle/f'master_{k}.csv').read_bytes() for k in MANUAL}
    import hashlib
    if {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()} != m['contract']['new']:
        raise ValueError('Pinned manual bundle changed')
    return tables(raw), m


def run(kind, prepared, base_model, history, validation, bundle, output, threads):
    model_dir = HERE.parent / MODEL_DIRS[kind]
    sys.path.insert(0, str(model_dir))
    old_path = prepared/f'{kind}_observed.joblib'
    old_manifest_path = old_path.with_suffix('.manifest.json')
    base_path = base_model/'models.joblib'
    base_manifest = base_model/'report.json'
    if (file_hash(old_path) != read_json(old_manifest_path)['frame_sha256']
            or file_hash(base_path) != read_json(base_manifest)['model_sha256']):
        raise ValueError('Observed historical labels or baseline weights changed')
    packs = [load_pack(p, kind) for p in history]
    valid, info, end, eval_sources = load_pack(validation, kind)
    anchor = pd.Timestamp(info['contract']['start_jst'])
    if any(p[2] >= anchor for p in packs):
        raise ValueError('Evaluation training packs must have completed observations before the test origin')
    masters, manual = guard_bundle(bundle)
    if any(m['contract']['manual_capture'] != manual['feature_capture_jst'] for _, m, _, _ in
           [*packs, (valid, info, end, eval_sources)]):
        raise ValueError('Feature packs do not use the same manual capture')
    feature_schema = old_feature_schema(joblib.load(base_path), kind)
    n, c = feature_schema
    old = joblib.load(old_path)
    older_end = pd.Timestamp(old.attrs['observation_cutoff'])
    if older_end >= anchor:
        raise ValueError('Old training archive must precede the replay origin')
    old = patch_manual(old, masters)
    columns = list(dict.fromkeys(WIDE_KEYS + ['duplicate_group', 'semantic_text_hash'] + n + c + names(kind)))
    if any(col not in f for f in [old, valid, *[p[0] for p in packs]] for col in columns):
        raise ValueError('The fixed feature/label contract is incomplete')
    all_paths = {str(p) for _, m, _, _ in [*packs, (valid, info, end, eval_sources)]
                 for p in m['contract']['guards']}
    all_paths |= {str(p) for folder in [*history, validation] for p in
                  (folder/'report.json', folder/'features.joblib')}
    all_paths |= {str(p) for p in [old_path, old_manifest_path, base_path, base_manifest, bundle/'report.json',
                  *(bundle/f'master_{k}.csv' for k in MANUAL), Path(__file__), HERE/'snapshot_inputs.py',
                  HERE/'pooled_demand_hazard.py', HERE/'demand_rank_candidate.py', HERE/'evaluate_frozen_holdout.py',
                  HERE/'alternative_horizon_candidate.py', model_dir/'modeling.py',
                  model_dir/'features.py', model_dir/'config.py']}
    guards = {p: file_hash(p) for p in sorted(all_paths)}
    spec = {'kind': kind, 'training_cutoff_jst': str(end), 'replay_origin_jst': str(anchor),
            'retrospective_metadata': manual['feature_capture_jst'], 'threads': threads, 'inputs': guards}
    dest = output / fingerprint('decision_refresh', spec)[:20]
    if dest.exists():
        prior = read_json(dest/'report.json')
        if prior['contract'] != spec or any(file_hash(dest/k) != v for k, v in prior['outputs'].items()):
            raise ValueError('Stored refresh model does not match its report')
        return dest
    prior_packs = [(old, older_end), *[(f, at) for f, _, at, _ in packs]]
    replay = pd.concat([matured(f[columns], kind, anchor, at) for f, at in prior_packs], ignore_index=True)
    identity_paths = eval_sources + [p for _, _, _, paths in packs for p in paths]
    identity = pair_identities(list(dict.fromkeys(identity_paths)))
    replay, purged = remove_overlap(replay, valid, identity)
    final = pd.concat([matured(f[columns], kind, end, at) for f, at in [*prior_packs, (valid, end)]], ignore_index=True)
    if replay.duplicated(WIDE_KEYS).any() or final.duplicated(WIDE_KEYS).any():
        raise ValueError('Repeated training origin/listing key')
    print(f'{kind}: replay train {len(replay):,}, purge {purged:,}, score {len(valid):,}, final train {len(final):,}',
          flush=True)
    models = fit_all(replay, kind, n, c, threads)
    risks = {**archived_arrays(valid, info, kind), **forecast(models, valid, kind)}
    results, predictions = score_forecasts(valid, risks, kind)
    final_models = fit_all(final, kind, n, c, threads)
    before = forecast(final_models, valid.iloc[:20], kind)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='fit_stage_', dir=output) as temp:
        staged = Path(temp)/'result'
        staged.mkdir()
        atomic_joblib(final_models, staged/'models.joblib')
        restored = forecast(joblib.load(staged/'models.joblib'), valid.iloc[:20], kind)
        for name in before:
            np.testing.assert_array_equal(before[name], restored[name])
        atomic_joblib(predictions, staged/'predictions.joblib')
        atomic_json(staged/'report.json', {'status': 'retrospective_candidate_not_promoted',
            'results': results, 'contract': spec, 'fit_rows': len(final), 'purged_rows': purged,
            'replay_fit_rows': len(replay), 'evaluation_scope': info['scope'],
            'archive_baselines_are_unmodified': True, 'replay_manual_available_at_origin': False,
            'outputs': {name: file_hash(staged/name) for name in ('models.joblib', 'predictions.joblib')}})
        staged.rename(dest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=BASELINE, required=True)
    for name in ('prepared', 'base-model', 'bundle', 'validation'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--history', action='append', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ARTIFACTS/'decision_refresh_models')
    parser.add_argument('--threads', type=int, choices=range(1, 17), default=4)
    a = parser.parse_args()
    print(run(a.kind, a.prepared.resolve(), a.base_model.resolve(), [p.resolve() for p in a.history],
              a.validation.resolve(), a.bundle.resolve(), a.output.resolve(), a.threads))
