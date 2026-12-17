"""Apply frozen demand/alternative models to a Git-backed future holdout."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from alternative_horizon_candidate import LabelProgress
from alternative_labels import AlternativeLabels
from demand_observations import ActiveObservationIndex, label_with_active_evidence
from demand_refinement_metrics import ranking_at_fraction
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from holdout_endpoint_audit import fresh_active
from holdout_semantic_scope import read_scope
from observation import arrival_records, coverage_records, read_snapshot, snapshot_end
from progress import atomic_json
from snapshot_inputs import pair_identities, prepare_snapshot
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DECISION = HERE.parent
MODEL_DIRS = {'demand': 'demand_state_model', 'alternative': 'alternative_arrival_model',
              'bridge': 'model16_price_bridge', 'buy': 'buy_timing_model'}
BASE_TRAIN = HERE / 'artifacts' / 'label_repair_training_20261112_v2' / 'prepared'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def input_paths(scope, plan, normalize_only=False):
    for path, digest in plan['contract']['manifests'].items():
        if file_hash(path) != digest:
            raise ValueError('Original Git snapshot manifest changed')
    semantic_path = scope / 'decision_semantic_report.json'
    files = {name: scope / name for name in ('decision_semantic_features.csv',
                                             'decision_semantic_manifest.json')}
    if not normalize_only:
        semantic = read_json(semantic_path)
        if (not semantic['quality_gate_passed']
                or file_hash(files['decision_semantic_features.csv']) != semantic['sha256']):
            raise ValueError('Decision semantic cache is incomplete or changed')
    proof = read_json(Path(plan['target']) / 'snapshot_evidence.json')
    from datetime import date
    origin_utc = pd.Timestamp(plan['start_jst'], tz='Asia/Tokyo').tz_convert('UTC')
    deadline = origin_utc + pd.Timedelta(days=plan['contract']['alternative_label_days'])
    arrival = proof['arrival_scope']
    if (not isinstance(arrival, dict) or date.fromisoformat(arrival['from_utc_date']) > origin_utc.date()
            or date.fromisoformat(arrival['through_utc_date']) < deadline.date()):
        raise ValueError('Alternative outcome interval exceeds the arrival evidence')
    scope_proof = scope / 'normalized_snapshots.json'
    if scope_proof.exists():
        normalized = read_json(scope_proof)
        if normalized['input_manifests'] != plan['contract']['manifests']:
            raise ValueError('Normalized snapshots refer to different inputs')
        if any(file_hash(path) != hash for path, hash in normalized['files'].items()):
            raise ValueError('Normalized snapshot was changed')
    else:
        paths = {name: prepare_snapshot(Path(plan[name]), scope / f'normalized_{name}')
                 for name in ('source', 'target')}
        normalized = {name: str(path) for name, path in paths.items()}
        normalized['input_manifests'] = plan['contract']['manifests']
        normalized['files'] = {str(p): file_hash(p) for f in paths.values() for p in f.iterdir() if p.is_file()}
        atomic_json(scope_proof, normalized)
    return Path(normalized['source']), Path(normalized['target']), files


def manual_paths():
    metadata = read_json(BASE_TRAIN / 'demand_observed.manifest.json')
    parent = Path(read_json(BASE_TRAIN / 'manifest.json')['parent_prepared']) / 'frozen_context'
    files = {}
    for name in ('artist', 'venue', 'tour'):
        path, = parent.glob(f'*_master_{name}.csv')
        if file_hash(path) != metadata['input_hashes'].get(str(path)):
            raise ValueError('Frozen manual metadata differs from model input')
        files[name] = path
    return files


def load_recipe(folder, kind, start):
    metadata = read_json(folder / 'report.json')
    file = folder / 'models.joblib'
    if (metadata['contract']['kind'] != kind or metadata['status'] != 'frozen_unscored'
            or metadata.get('holdout_files_read') != 0 or file_hash(file) != metadata['model_sha256']
            or pd.Timestamp(metadata['training_cutoff_jst']) >= start):
        raise ValueError('Frozen model integrity/time check failed')
    return joblib.load(file), metadata


def bridge_prices(source, scope, files, start, manual, model16_reference=None):
    import build_fair_price_cache as bridge
    output = scope / 'holdout_fair_price.joblib'
    meta = read_json(BASE_TRAIN / 'demand_observed.manifest.json')
    parent = Path(read_json(BASE_TRAIN / 'manifest.json')['parent_prepared']) / 'frozen_context'
    artifact, = parent.glob('*_model16.joblib')
    if file_hash(artifact) != meta['input_hashes'][str(artifact)]:
        raise ValueError('Frozen Model16 bridge weights changed')
    payload = joblib.load(artifact)
    full = bridge.load_snapshot(source)
    active = fresh_active(full, start)
    hist = bridge.clean_model16_population(full)
    target = bridge.add_asof_market_features(full, active, hist)
    # Use the exact frozen manual tables with the original bridge function.
    original_read_csv = pd.read_csv
    def read_patched(path, *args, **kwargs):
        name = Path(path).name if isinstance(path, (str, Path)) else None
        candidate = {f'master_{kind}.csv': p for kind, p in manual.items()}.get(name, path)
        return original_read_csv(candidate, *args, **kwargs)
    with patch.object(bridge.pd, 'read_csv', read_patched), \
         patch.object(bridge, 'SEMANTIC_FILE', files['decision_semantic_features.csv']), \
         patch.object(bridge, 'SEMANTIC_MANIFEST', files['decision_semantic_manifest.json']):
        target = bridge.merge_masters(target)
        target = bridge.merge_semantics(bridge.add_model16_features(target))
    values = bridge.predict_model16(payload, target)
    # Match the feature construction used for the frozen decision training:
    # no in-sample Model16 score for its own training listings.
    reference = model16_reference or bridge.MODEL16_ARTIFACT.parent
    oof_proof = read_json(reference / 'incremental_baseline.json')
    oof_path = reference / bridge.MODEL16_OOF.name if model16_reference else bridge.MODEL16_OOF
    if (oof_proof['model_sha256'] != file_hash(artifact)
            or oof_proof['oof_sha256'] != file_hash(oof_path)):
        raise ValueError('The bridge Model16 OOF evidence has changed')
    oof = pd.read_csv(oof_path, usecols=['ticket_id', 'pred_global_convex_ensemble'],
                      dtype={'ticket_id': str}).set_index('ticket_id', verify_integrity=True)
    historical = target.ticket_id.astype(str).map(oof.pred_global_convex_ensemble)
    result = pd.DataFrame({'ticket_id': target.ticket_id, 'fair_price': np.where(
        historical.notna(), historical, values)})
    if result.ticket_id.duplicated().any() or result.empty:
        raise ValueError('Incomplete scoped fair price keys')
    atomic_joblib(result, output)
    atomic_json(scope / 'holdout_fair_price.json', {'output_sha256': file_hash(output),
                 'model16_sha256': file_hash(artifact), 'model16_oof_rows': int(historical.notna().sum()),
                 'rows': len(result), 'source': str(source),
                 'scope': 'source fresh listing set only; no target fields supplied'})


def loader_scope(kind, files, manual):
    import data_loader
    stack = ExitStack()
    stack.enter_context(patch.object(data_loader, 'SEMANTIC_FEATURES_FILE', files['decision_semantic_features.csv']))
    stack.enter_context(patch.object(data_loader, 'SEMANTIC_MANIFEST_FILE', files['decision_semantic_manifest.json']))
    stack.enter_context(patch.object(data_loader, '_load_master' if kind == 'demand' else '_read_manual',
                                      lambda name: pd.read_csv(manual[name], low_memory=False)))
    return data_loader, stack


def source_features(kind, source, scope, files, start, manual):
    from features import add_market_features
    loader, context = loader_scope(kind, files, manual)
    with context:
        semantic = loader.attach_complete_semantics
        with ExitStack() as omit:
            # The market history needs recorded prices and statuses, not LLM
            # features for every archived sold/deleted description.
            omit.enter_context(patch.object(loader, 'attach_complete_semantics', lambda f: f))
            if kind == 'demand':
                omit.enter_context(patch.object(loader, 'attach_complete_fair_price', lambda f: f))
            full = loader.load_tickets(source)
        full.attrs = {}
        active = full.loc[full.status.eq('listing') & full.observation_state.eq('active')
                          & full.last_observed_at.between(start - pd.Timedelta(hours=2), start)
                          & (full.performance_at.isna() | full.performance_at.gt(start))].copy()
        active = semantic(active)
    active = active.assign(landmark_at=start)
    active['days_since_listing'] = (start-active.first_observed_at).dt.total_seconds()/86400
    active['days_until_event'] = (active.performance_at-start).dt.total_seconds()/86400
    if kind == 'demand':
        p = scope / 'holdout_fair_price.joblib'
        if file_hash(p) != read_json(p.with_suffix('.json'))['output_sha256']:
            raise ValueError('Scoped fair-price features missing or changed')
        active = active.merge(joblib.load(p), on='ticket_id', how='left', validate='one_to_one')
        if active.fair_price.isna().any() or active.fair_price.le(0).any():
            raise ValueError('No partial fair-price features for the prediction cohort')
    frame = add_market_features(active, full, snapshot_as_of=start, freshness_hours=2)
    if frame.empty or frame.market_active_count.le(0).any():
        raise ValueError('Could not establish source-time market inventory')
    return frame


def predicts(kind, frame, models, horizons):
    if kind == 'demand':
        from demand_rank_candidate import predict
        from probability_paths import project_probability_paths
        return {recipe: np.clip(project_probability_paths(np.stack([
            predict(bundle['estimators'][str(h)], frame[bundle['features']]) for h in horizons
            ], axis=1)), 0, 1) for recipe, bundle in models.items()}
    from modeling import predict_positive_probability
    result = {}
    for name, bundle in models.items():
        columns, estimators = bundle['features'], bundle['estimators']
        values = [predict_positive_probability(
            estimators['joint'], frame[columns].assign(prediction_horizon=h))
            if 'joint' in estimators else predict_positive_probability(estimators[str(h)], frame[columns])
            for h in horizons]
        result[name] = np.maximum.accumulate(np.column_stack(values), axis=1)
    return result


def actuals(kind, source, target, frame, start, end, files, manual, max_arrival_days,
            *, opportunities=None):
    from demand_rank_candidate import logical_key
    identities = pair_identities([source, target])
    initial, later = read_snapshot(source, identities), read_snapshot(target, identities)
    if snapshot_end(initial) != start or snapshot_end(later) != end:
        raise ValueError('Prediction/outcome times differ from the fixed input plan')
    later = later.set_index('logical_id', verify_integrity=True)
    frame['ticket_id'] = [logical_key(r.event_id, r.ticket_id, identities) for r in frame.itertuples()]
    if frame.ticket_id.duplicated().any():
        raise ValueError('Alias conflict in source predictions')
    records = coverage_records([target])
    if kind == 'demand':
        index = ActiveObservationIndex(records, identities, cutoff=end, wanted=set(frame.ticket_id))
        labels = {}
        for h in HORIZONS:
            deadline = start + pd.Timedelta(days=h)
            labels[h] = [label_with_active_evidence(r, later.loc[r.ticket_id]
                         if r.ticket_id in later.index else None, start, h, index, r.ticket_id)
                         if deadline <= end and (pd.isna(r.performance_at) or r.performance_at > deadline)
                         else -1 for r in frame.itertuples()]
        return labels, {}
    from config import MIN_SAVINGS_PCT, MIN_SAVINGS_YEN, SEMANTIC_COMPARABLE_FIELDS
    arrivals = later.loc[~later.index.isin(initial.logical_id)]
    compatible = arrivals.loc[arrivals.event_id.isin(frame.event_id)
                              & arrivals.first_observed_at.gt(start)
                              & arrivals.first_observed_at.le(start+pd.Timedelta(days=max_arrival_days))]
    loader, context = loader_scope(kind, files, manual)
    with context:
        semantic = loader.attach_complete_semantics
        with patch.object(loader, 'attach_complete_semantics', lambda f: f):
            target_tickets = loader.load_tickets(target)
        target_tickets.attrs = {}
        candidates = semantic(target_tickets.loc[target_tickets.ticket_id.isin(compatible.ticket_id)])
    labeler = AlternativeLabels(candidates, compatible, arrival_records(target, identities), records,
                start, ['quantity', 'ticket_type', 'name_type', *SEMANTIC_COMPARABLE_FIELDS],
                MIN_SAVINGS_YEN, MIN_SAVINGS_PCT, LabelProgress())
    labels, savings = {}, {}
    for h in HORIZONS:
        if h <= max_arrival_days:
            labels[h], savings[h] = labeler.for_horizon(frame, h)
            if opportunities is not None:
                opportunities[h] = labeler.opportunities[str(h)]
        else:
            labels[h], savings[h] = [-1]*len(frame), [np.nan]*len(frame)
    return labels, savings


def evaluate(kind, source, target, scope, plan, files, model_folder, manual):
    from strict_summary import score
    start, end = pd.Timestamp(plan['start_jst']), pd.Timestamp(plan['end_jst'])
    models, meta = load_recipe(model_folder, kind, start)
    print(f'{kind}: source features and frozen inference', flush=True)
    frame = source_features(kind, source, scope, files, start, manual)
    p = predicts(kind, frame, models, HORIZONS)
    print(f'{kind}: join independently observed outcomes after prediction', flush=True)
    labels, savings = actuals(kind, source, target, frame, start, end, files, manual,
                              plan['contract']['alternative_label_days'])
    columns = ['ticket_id', 'event_id', 'landmark_at', 'price']
    if kind == 'demand':
        columns += ['fair_price', 'market_price_q25']
    # Forward-in-time evaluation can legitimately include ongoing listings
    # already observed before the cutoff. Disclose that cohort separately so
    # it is not confused with performance on new offers and text.
    training_path = BASE_TRAIN / f'{kind}_observed.joblib'
    if file_hash(training_path) != meta['contract']['files'].get(str(training_path)):
        raise ValueError('Cannot verify the training cohort for overlap diagnostics')
    training = joblib.load(training_path)
    target_prefix = 'state' if kind == 'demand' else 'alternative'
    trained = training.loc[training[[f'{target_prefix}_{h}d' for h in HORIZONS]].ge(0).any(axis=1)]
    seen_id = frame.ticket_id.isin(trained.ticket_id)
    seen_text = frame.semantic_text_hash.isin(trained.semantic_text_hash)
    novel = ~(seen_id | seen_text)
    base = frame[columns].assign(origin='heldout_november', seen_training_ticket=seen_id,
                                 seen_training_description=seen_text)
    result, scores = [], {}
    for recipe, probabilities in p.items():
        scores[recipe] = {}
        for i, h in enumerate(HORIZONS):
            y = np.asarray(labels[h], dtype=int)
            known = y >= 0
            part = base.assign(horizon_days=h, recipe=recipe,
                               horizon_complete=bool(start+pd.Timedelta(days=h) <= end))
            if kind == 'demand':
                part['true_state'] = y
                part[['p_active', 'p_sold', 'p_deleted']] = probabilities[:, i]
                item = score(y[known], probabilities[known, i]) if known.any() else {}
                item['top_10_percent'] = ranking_at_fraction(part)
            else:
                from modeling import metrics
                part['true_alternative'], part['potential_savings'] = y, savings[h]
                part['p_alternative'] = probabilities[:, i]
                item = metrics(y[known], probabilities[known, i]) if len(set(y[known])) == 2 else {
                    'status': 'insufficient_both_classes'}
            item['unknown_rows'] = int((~known).sum())
            item['confirmed_counts'] = {str(k): int((y == k).sum())
                                        for k in range(3 if kind == 'demand' else 2)}
            unknown_novel = novel & ~known
            known_novel = novel & known
            classes = {str(k): int((known_novel & (y == k)).sum())
                       for k in range(3 if kind == 'demand' else 2)}
            item['unseen_ticket_and_description'] = {
                'rows': int(novel.sum()), 'unknown': int(unknown_novel.sum()), 'classes': classes}
            if len(set(y[known_novel])) >= 2:
                from sklearn.metrics import log_loss
                item['unseen_ticket_and_description']['log_loss'] = float(
                    log_loss(y[known_novel], probabilities[known_novel, i],
                             labels=list(range(3 if kind == 'demand' else 2))))
            scores[recipe][str(h)] = item
            result.append(part)
    dest = scope / f'{kind}_holdout_predictions.joblib'
    atomic_joblib(pd.concat(result, ignore_index=True), dest)
    atomic_json(scope / f'{kind}_holdout_report.json', {
        'status': 'diagnostic_not_promoted', 'selection': meta['contract']['candidate'],
        'predictions_sha256': file_hash(dest), 'training_model_sha256': meta['model_sha256'],
        'input_overlap': {'same_training_id': int(seen_id.sum()), 'same_training_description': int(seen_text.sum()),
                          'unseen_id_and_description': int(novel.sum())},
        'origin_jst': str(start), 'target_jst': str(end), 'score': scores})


def evaluate_buy(scope):
    from buy_aligned_candidate import KEYS, align, evaluate as evaluate_policies
    saved = {}
    for kind in ('demand', 'alternative'):
        report = read_json(scope / f'{kind}_holdout_report.json')
        item = scope / f'{kind}_holdout_predictions.joblib'
        if file_hash(item) != report['predictions_sha256'] or report['status'] != 'diagnostic_not_promoted':
            raise ValueError(f'Saved holdout {kind} prediction hash mismatch')
        saved[kind] = joblib.load(item), report
    (d, rd), (a, ra) = saved['demand'], saved['alternative']
    if (rd['origin_jst'], rd['target_jst']) != (ra['origin_jst'], ra['target_jst']):
        raise ValueError('Demand and alternative holdouts are not the same time interval')
    context = d.loc[d.recipe.eq('multiclass') & d.horizon_days.eq(min(HORIZONS))]
    reports, outputs, common = {}, [], None
    for pairing, demand, alternative in [
        ('baseline', 'multiclass', 'independent'),
        ('demand_only', rd['selection'], 'independent'),
        ('alternative_only', 'multiclass', ra['selection']),
        ('both_candidates', rd['selection'], ra['selection']),
    ]:
        frame = align(d[d.recipe.eq(demand)], a[a.recipe.eq(alternative)], context)
        labels = frame[KEYS + ['true_state', 'true_alternative', 'potential_savings']].sort_values(KEYS)
        labels = labels.reset_index(drop=True)
        if common is None:
            common = labels
        else:
            pd.testing.assert_frame_equal(common, labels)
        evaluate_policies(frame, reports, outputs, pairing)
    output = scope / 'buy_holdout_actions.joblib'
    atomic_joblib(pd.concat(outputs, ignore_index=True), output)
    atomic_json(scope / 'buy_holdout_report.json', {
        'status': 'diagnostic_not_promoted', 'origin_jst': rd['origin_jst'],
        'target_jst': rd['target_jst'], 'action_sha256': file_hash(output),
        'predictions': {kind: report['predictions_sha256'] for kind, (_, report) in saved.items()},
        'evaluation': reports, 'actual_purchases_observed': False})


def main(args):
    scope = args.scope.resolve()
    _, plan = read_scope(scope)
    if args.kind == 'buy':
        sys.path.insert(0, str(DECISION / MODEL_DIRS['buy']))
        evaluate_buy(scope)
        return
    source, target, files = input_paths(scope, plan, args.kind == 'normalize')
    if args.kind == 'normalize':
        return
    sys.path.insert(0, str(DECISION / MODEL_DIRS[args.kind]))
    manual = manual_paths()
    if args.kind == 'bridge':
        bridge_prices(source, scope, files, pd.Timestamp(plan['start_jst']), manual,
                      args.model16_reference)
    else:
        evaluate(args.kind, source, target, scope, plan, files, args.model_folder.resolve(), manual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--kind', choices=('normalize', 'bridge', 'demand', 'alternative', 'buy'), required=True)
    parser.add_argument('--model-folder', type=Path)
    parser.add_argument('--model16-reference', type=Path)
    args = parser.parse_args()
    if args.kind in ('demand', 'alternative') and not args.model_folder:
        parser.error('--model-folder is required for demand/alternative')
    main(args)
