"""Controlled development; never changes Model16 or legacy Model18 artifacts."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from config import ROOT, MODEL_DIR, SEMANTIC_FEATURES_FILE, PIPELINE_VERSION
from dataset import snapshots, basic_clean, boundaries, apply_boundaries, features
from experiments import (EXPERTS, forward_splits, settings_from_reference, feature_schema,
                         fit_expert, predict_expert, predict, inherited_weights,
                         development_selection, make_payload)
from modeling import metrics
from experiments import single_expert_selection
from provenance import (V2_DIR, read_json, write_json, save_joblib, reference,
                        input_manifest, fingerprint, digest)

# Fixed engineering defaults, not optimized using final evaluation labels.
GATES = dict(mape_tolerance_points=.10, major_event_min_rows=30,
             major_event_max_mae_ratio=1.05, minimum_days=7, minimum_events=5,
             maximum_unavailable_semantic_rate=.01)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.csv')
    frame.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)


class SemanticPreparationRequired(RuntimeError):
    """The preparation gate stopped a requested action before training."""


def prepare(args):
    SEMANTIC_FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not SEMANTIC_FEATURES_FILE.exists():
        # Seed only on the first run. Reuse exact text keys from the same JSON
        # feature pipeline, preferring a successful extraction to a fallback.
        sources = [ROOT / f'hybrid_AI_model{n}/artifacts/semantic_features.json' for n in (17, 16, 15)]
        cached = {}
        for source in sources:
            if not source.exists():
                continue
            for description, value in read_json(source).items():
                if description not in cached or (value.get('semantic_available') and not cached[description].get('semantic_available')):
                    cached[description] = value
        if cached:
            write_json(SEMANTIC_FEATURES_FILE, cached)
    command = [sys.executable, str(MODEL_DIR / 'extract_semantics.py'), '--historical']
    if args.cutoff is not None:
        command.extend(['--cutoff', args.cutoff, '--reference', args.reference])
        if args.end is not None:
            command.extend(['--end', args.end])
    if args.retry_failed:
        command.append('--retry-failed')
    subprocess.run(command, check=True)


def observation_deadline(value, latest, option):
    """Date-only deadlines include their full observation day, never a later day."""
    if value is None:
        return latest
    value = value.strip()
    date_only = re.fullmatch(r'\d{4}-\d{2}-\d{2}', value) is not None
    try:
        if not date_only and not re.fullmatch(r'\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?', value):
            raise ValueError(value)
        stamp = pd.Timestamp(value)
    except ValueError:
        raise ValueError(f'{option}: YYYY-MM-DD または YYYY-MM-DD HH:MM:SS を指定してください: {value!r}') from None
    if date_only:
        if stamp.date() > latest.date():
            raise ValueError(f'{option}: 指定日 {value} は最終観測日 {latest.date()} より後です。')
        day_end = stamp + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        return min(day_end, latest)
    return stamp


def split_inputs(args, ref):
    universe, latest = snapshots()
    reference_cutoff = pd.Timestamp(ref['baseline']['training_cutoff'])
    cutoff = (observation_deadline(args.cutoff, latest, '--cutoff') if args.cutoff is not None
              else latest if args.stage == 'update' else reference_cutoff)
    end = observation_deadline(args.end, latest, '--end')
    if not reference_cutoff <= cutoff <= end <= latest:
        raise ValueError(f'基準モデルの締切 ≤ 学習締切 ≤ 評価終了 ≤ 最終観測が必要です: '
                         f'{reference_cutoff} ≤ {cutoff} ≤ {end} ≤ {latest}')
    clean = basic_clean(universe)
    valid = clean[clean.timestamp_valid]
    train = valid[valid.prediction_at.le(cutoff) & valid.label_observed_at.le(cutoff)].copy()
    future = valid[valid.prediction_at.gt(cutoff) & valid.prediction_at.le(end)
                   & valid.label_observed_at.le(end)].copy()
    overlap = reference_overlap(future, ref)
    future_before_quarantine = len(future)
    future = future.loc[~overlap].copy()
    sold_first = int((~future.seen_listing).sum())
    future = future.loc[future.seen_listing].copy()
    counts = dict(raw_snapshot_rows=universe.attrs.get('raw_snapshot_rows'), logical_rows=len(universe),
                  sold_rows=int(universe.status.eq('sold').sum()), fixed_clean_rows=len(clean),
                  invalid_sold_timestamps=int((~clean.timestamp_valid).sum()),
                  train_before_quantiles=len(train), train_after_quantiles=len(apply_boundaries(train, boundaries(train))),
                  future_before_reference_quarantine=future_before_quarantine,
                  reference_training_overlap_quarantined=int(overlap.sum()),
                  sold_first_excluded_from_primary=sold_first,
                  future_rows=len(future), clock_changed_rows=int(universe.prediction_at.ne(universe.first_observed_at).sum()))
    return universe, train, future, cutoff, end, counts


def comparison_preparation_rows(args):
    _, train, future, cutoff, end, _ = split_inputs(args, reference(args.reference))
    print(f'[Model18] cutoff={cutoff}, end={end}, train={len(train):,}, evaluation={len(future):,}', flush=True)
    return pd.concat([train, future], ignore_index=True)


def reference_overlap(frame, ref):
    population = ref['population']
    return frame.logical_id.isin(population.logical_ticket_id) | frame.ticket_id.astype(str).isin(population.ticket_id)


def population_reconciliation(universe, train, cutoff, ref):
    """Disjoint waterfall of reference logical IDs, not inferred row totals."""
    reference_ids = set(ref['population'].logical_ticket_id.astype(str))
    remaining = set(reference_ids)
    steps = {}
    stages = [('absent_from_canonical_history', universe),
              ('not_sold', universe[universe.status.eq('sold')]),
              ('fixed_model13_exclusions', basic_clean(universe)),
              ('invalid_observation_times', basic_clean(universe).loc[lambda x: x.timestamp_valid]),
              ('label_not_available_by_cutoff', basic_clean(universe).loc[lambda x: x.label_observed_at.le(cutoff)]),
              ('features_not_available_by_cutoff', train),
              ('training_quantile_exclusions', apply_boundaries(train, boundaries(train)))]
    for name, frame in stages:
        ids = set(frame.logical_id.astype(str))
        steps[name] = len(remaining - ids)
        remaining &= ids
    final_ids = set(stages[-1][1].logical_id.astype(str))
    return dict(reference_rows=len(ref['population']), reference_unique_logical_ids=len(reference_ids),
                reference_exclusion_waterfall=steps, retained_reference_ids=len(remaining),
                added_model18_ids=len(final_ids-reference_ids), final_model18_ids=len(final_ids))


def semantics_check(rows):
    cache = read_json(SEMANTIC_FEATURES_FILE) if SEMANTIC_FEATURES_FILE.exists() else {}
    text = rows.raw_description.fillna('').astype(str).drop_duplicates()
    present = [cache[t] for t in text if t in cache]
    unavailable = sum(not bool(v.get('semantic_available', 0)) for v in present)
    return {'required_descriptions': len(text), 'missing_descriptions': int((~text.isin(cache)).sum()),
            'cached_unavailable_descriptions': unavailable,
            'available_description_rate': (len(present)-unavailable)/max(1,len(text))}, cache


def semantic_errors(summary):
    errors = []
    if summary['missing_descriptions']:
        errors.append(f'意味特徴JSONが未生成: {summary["missing_descriptions"]:,} / {summary["required_descriptions"]:,} 件。'
                      '[12 価格18][1 準備] を実行してください')
    rate = summary['cached_unavailable_descriptions']/max(1,summary['required_descriptions'])
    if rate > GATES['maximum_unavailable_semantic_rate']:
        errors.append(f'意味特徴の抽出失敗: {summary["cached_unavailable_descriptions"]:,} 件 ({rate:.2%} > 1%)。'
                      '[12 価格18][1 準備] で再試行してください')
    return errors


def build_frames(universe, train, future):
    frame = features(pd.concat([train, future], ignore_index=True), universe)
    if frame.logical_id.duplicated().any():
        raise ValueError('Feature/manual merge duplicated logical tickets')
    if set(frame.logical_id) != set(train.logical_id) | set(future.logical_id):
        raise ValueError('Feature preparation changed the evaluation population')
    return (frame[frame.logical_id.isin(train.logical_id)].reset_index(drop=True),
            frame[frame.logical_id.isin(future.logical_id)].reset_index(drop=True))


def preflight(args):
    ref = reference(args.reference)
    universe, train, future, cutoff, end, counts = split_inputs(args, ref)
    from legacy_loader import merge_masters
    import hashlib
    rows = pd.concat([train, future], ignore_index=True)
    enriched = merge_masters(rows)
    columns = ['base_price', 'capacity', 'total_stages', 'lottery_date']
    missing = enriched[columns].isna()
    atomic_csv(V2_DIR / 'manual_inputs_pending.csv', enriched.loc[missing.any(axis=1),
               ['event_id', 'venue', 'group_slug'] + columns].drop_duplicates())
    semantic, _ = semantics_check(rows)
    report = dict(pipeline_version=PIPELINE_VERSION, training_executed=False,
                  reference=str(ref['folder']), reference_hashes=ref['hashes'], cutoff=str(cutoff), end=str(end),
                  population=counts, semantics=semantic, missing_manual_rows=missing.sum().to_dict(),
                  gates=GATES, development_only=True,
                  caveat='Sold-first rows estimate retrospective price, not proven listing-time accuracy. Shared manual metadata is not historically versioned.')
    report['reference_population_reconciliation'] = population_reconciliation(universe, train, cutoff, ref)
    errors = []
    if len(train) < 100:
        errors.append('Fewer than 100 training rows')
    if future.empty:
        errors.append('No future rows for backtest; current Model16 needs later observations')
    errors.extend(semantic_errors(semantic))
    check = train.reset_index(drop=True).copy()
    normalized = check.raw_description.fillna('').astype(str).str.replace(r'\s+', '', regex=True).str.lower()
    check['duplicate_group'] = normalized.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
    try:
        splits = forward_splits(check)
        report['development_folds'] = [{'fold': f, 'train_rows': len(a), 'valid_rows': len(b)} for f, a, b in splits]
    except ValueError as exc:
        errors.append(str(exc))
    report['blocking_errors'], report['ready_for_backtest'] = errors, not errors
    write_json(V2_DIR / 'preflight.json', report)
    return report


def audit():
    ref = reference('legacy')
    old = read_json(MODEL_DIR / 'artifacts/candidate.manifest.json')['input_manifest']
    changed, absent = [], []
    for key, value in old.items():
        key = key.replace('\\', '/')
        path = ROOT / key
        if not path.exists():
            absent.append(key)
        elif digest(path) != value:
            changed.append(key)
    reports = []
    for path in sorted((MODEL_DIR / 'artifacts/evaluations').glob('*/predictions.csv')):
        frame = pd.read_csv(path)
        if not {'price', 'prediction_model16', 'prediction_model18'} <= set(frame):
            continue
        delta = (frame.prediction_model18-frame.price).abs() - (frame.prediction_model16-frame.price).abs()
        item = {'path': str(path), 'rows': len(frame),
                'model16': metrics(frame.price, frame.prediction_model16),
                'model18': metrics(frame.price, frame.prediction_model18),
                'top10_worsening_contribution_yen': float(delta.nlargest(10).sum()/len(frame))}
        for key in ('event_id', 'sold_at_source', 'seen_listing'):
            if key in frame:
                item[key] = {str(k): {'rows': len(p), 'model16': metrics(p.price, p.prediction_model16),
                                     'model18': metrics(p.price, p.prediction_model18)}
                             for k, p in frame.groupby(key, dropna=False)}
        reports.append(item)
    report = dict(training_executed=False, legacy_reference=str(ref['folder']),
                  reference_hashes=ref['hashes'], changed_old_inputs=changed, missing_old_inputs=absent,
                  exact_old_training_reproducible=not changed and not absent, saved_results=reports,
                  note='Saved predictions are reproducible. Missing historical manual/code/cache versions are not fabricated.')
    write_json(V2_DIR / 'legacy_audit.json', report)
    return report


def checkpoint_fit(path, name, frame, numeric, categorical, settings):
    if path.exists():
        print(f'REUSE {path.name}', flush=True)
        return joblib.load(path)
    expert = fit_expert(name, frame, numeric, categorical, settings)
    save_joblib(path, expert)
    return expert


def develop(folder, train, ref, refine):
    splits, inherited = forward_splits(train), inherited_weights(ref)
    candidates = {}
    for profile in ('compatible', 'recent', 'no_semantic'):
        numeric, categorical = feature_schema(ref, train, profile)
        for setting_name, settings in settings_from_reference(ref, refine).items():
            name = profile + '_' + setting_name
            parts, fit_stats = [], []
            for fold, ai, bi in splits:
                fit, valid = train.loc[ai], train.loc[bi]
                part = valid[['logical_id', 'price', 'prediction_at']].copy()
                part['fold'] = fold
                for expert_name in EXPERTS:
                    file = folder / name / f'fold_{fold}_{expert_name}.joblib'
                    expert = checkpoint_fit(file, expert_name, fit, numeric, categorical, settings[expert_name])
                    fit_stats.append({'fold': fold, 'expert': expert_name,
                                      'encoded_dimensions': expert.get('encoded_dimensions'),
                                      'original_fit_seconds': expert.get('fit_seconds')})
                    part[expert_name] = predict_expert(expert_name, expert, valid, numeric, categorical)
                parts.append(part)
            oof = pd.concat(parts, ignore_index=True)
            atomic_csv(folder / name / 'development_predictions.csv', oof)
            selection = development_selection(oof, inherited)
            candidates[name] = dict(profile=profile, settings=settings, numeric=numeric, categorical=categorical,
                                    fit_stats=fit_stats, **selection)
            for index, expert_name in enumerate(EXPERTS):
                candidates[name + '_' + expert_name] = dict(
                    profile=profile, settings=settings, numeric=numeric, categorical=categorical,
                    fit_stats=fit_stats, **single_expert_selection(oof, index))
    baseline = candidates['compatible_inherited']['check_inherited']
    eligible = {k: v for k, v in candidates.items()
                if v['check']['mape_pct'] <= baseline['mape_pct'] + GATES['mape_tolerance_points']}
    winner = min(eligible, key=lambda k: (eligible[k]['check']['mae_yen'],
                 sum(w > 1e-8 for w in eligible[k]['weights']), k))
    result = dict(selected=winner, candidates=candidates, inherited_weights=inherited.tolist(),
                  warning='Development only: inherited hyperparameters used source-period labels. Earlier folds choose weights; last fold chooses recipe. Not unbiased nested CV.',
                  folds=[dict(fold=f, train_rows=len(a), valid_rows=len(b),
                              valid_start=str(train.loc[b, 'prediction_at'].min()),
                              max_training_label=str(train.loc[a, 'label_observed_at'].max())) for f, a, b in splits])
    write_json(folder / 'selection.json', result)
    return result


def final_fit(folder, train, recipe, cutoff):
    experts = {name: checkpoint_fit(folder / f'final_{name}.joblib', name, train,
               recipe['numeric'], recipe['categorical'], recipe['settings'][name])
               for name, weight in zip(EXPERTS, recipe['weights']) if weight > 1e-8}
    return make_payload(experts, recipe['numeric'], recipe['categorical'], recipe['weights'], cutoff,
                        train.logical_id.astype(str))


def grouped_uncertainty(frame, delta):
    result = {}
    keys = {'event': frame.event_id.astype(str), 'day': frame.prediction_at.dt.date.astype(str),
            'text': frame.duplicate_group.astype(str)}
    for name, key in keys.items():
        groups = pd.DataFrame({'key': key.to_numpy(), 'delta': delta}).groupby('key').delta.agg(['sum', 'count'])
        n = len(groups)
        if n < 2:
            result[name] = {'groups': n, 'ci95_yen': None}
            continue
        rng = np.random.default_rng(42)
        ix = rng.integers(0, n, size=(1000, n))
        sample = groups['sum'].to_numpy()[ix].sum(axis=1) / groups['count'].to_numpy()[ix].sum(axis=1)
        result[name] = {'groups': n, 'ci95_yen': np.quantile(sample, [.025, .975]).tolist(),
                        'unstable_small_group_count': n < 10}
    return result


def comparison(frame, predictions, selected, bounds, train_groups, development):
    result = {'metrics': {k: metrics(frame.price, p) for k, p in predictions.items()},
              'rows': len(frame), 'selected_before_future_evaluation': selected,
              'development_only': development, 'auto_promoted': False, 'gates': GATES}
    masks = {'training_quantile_supplement': frame.logical_id.isin(apply_boundaries(frame, bounds).logical_id),
             'listing_observed_before_sold': frame.seen_listing.astype(bool),
             'sold_first_retrospective': ~frame.seen_listing.astype(bool),
             'unseen_text': ~frame.duplicate_group.isin(train_groups)}
    old = MODEL_DIR / 'artifacts/evaluations/7a9f22b6d589/predictions.csv'
    if old.exists():
        previous_ids = pd.read_csv(old, usecols=['logical_id'], dtype=str).logical_id
        masks['old_comparison_population_overlap'] = frame.logical_id.isin(previous_ids)
    result['subsets'] = {k: {'rows': int(m.sum()), 'metrics': {n: metrics(frame.loc[m, 'price'], np.asarray(p)[m])
                          for n, p in predictions.items()} if m.any() else None} for k, m in masks.items()}
    p16, p17 = np.asarray(predictions['model16_corrected_input']), np.asarray(predictions[selected])
    delta = np.abs(p17-frame.price.to_numpy()) - np.abs(p16-frame.price.to_numpy())
    result['uncertainty_mae_delta_18_minus_16'] = grouped_uncertainty(frame, delta)
    events = {}
    for event, ix in frame.groupby('event_id').groups.items():
        ix = np.asarray(list(ix))
        events[str(event)] = dict(rows=len(ix), model16=metrics(frame.loc[ix, 'price'], p16[ix]),
                                 model18=metrics(frame.loc[ix, 'price'], p17[ix]))
    result['events'] = events
    result['missing_manual_rows'] = frame[['base_price', 'capacity', 'total_stages', 'lottery_date']].isna().sum().to_dict()
    result['semantic_coverage'] = float(frame.semantic_available.gt(0).mean())
    a, b = result['metrics']['model16_corrected_input'], result['metrics'][selected]
    result['checks'] = dict(mae_improved=b['mae_yen'] < a['mae_yen'],
        mape_within_tolerance=b['mape_pct'] <= a['mape_pct']+GATES['mape_tolerance_points'],
        major_events_stable=all(v['model18']['mae_yen'] <= GATES['major_event_max_mae_ratio']*v['model16']['mae_yen']
                               for v in events.values() if v['rows'] >= GATES['major_event_min_rows']),
        enough_days=frame.prediction_at.dt.date.nunique() >= GATES['minimum_days'],
        enough_events=len(events) >= GATES['minimum_events'])
    result['eligible_for_manual_adoption_review'] = False
    result['historical_manual_availability_verified'] = False
    result['adoption_note'] = 'Manual metadata availability at prediction time is not proven. Metrics support review only, never automatic adoption.'
    result['caveat'] = 'Shared corrected inputs/current manual metadata, not exact historical Model16 deployment. Separate cluster intervals are sensitivity analyses, not joint multiway intervals. No listing-time claim for sold-first rows.'
    return result


def frozen_input_contract(manifest, cache):
    from manual_updates import capture_manual
    return {'manifest': manifest, 'manual_snapshots': capture_manual(manifest),
            'semantic_entry_hashes': {k: fingerprint(v) for k, v in cache.items()}}


def verify_future_inputs(contract):
    from manual_updates import MANUAL_KEYS, manual_audit, compatible_code_change
    current = input_manifest()
    semantic_key = SEMANTIC_FEATURES_FILE.relative_to(ROOT).as_posix()
    changed, migrations = [], []
    for key, value in contract['manifest'].items():
        if key == semantic_key or key in MANUAL_KEYS or current.get(key) == value:
            continue
        if compatible_code_change(key, value, current.get(key)):
            migrations.append({'path': key, 'before': value, 'after': current[key]})
        else:
            changed.append(key)
    cache = read_json(SEMANTIC_FEATURES_FILE) if SEMANTIC_FEATURES_FILE.exists() else {}
    changed_semantic = sum(fingerprint(cache.get(k)) != v for k, v in contract['semantic_entry_hashes'].items())
    if changed or changed_semantic:
        raise ValueError(f'Frozen inputs changed: {changed[:10]}, changed semantic entries={changed_semantic}. Historical data, predictive code and existing semantics must remain compatible.')
    audit = manual_audit(contract, current)
    audit.update(input_manifest=current, reviewed_code_migrations=migrations)
    return audit


def train_stage(args):
    started = time.perf_counter()
    ref = reference(args.reference, freeze=True)
    universe, train, future, cutoff, end, counts = split_inputs(args, ref)
    counts['reference_population_reconciliation'] = population_reconciliation(universe, train, cutoff, ref)
    semantic, cache = semantics_check(pd.concat([train, future], ignore_index=True))
    if semantic_errors(semantic):
        raise SemanticPreparationRequired('\n'.join(semantic_errors(semantic)) + '\n学習は開始していません。')
    if len(train) < 100 or (args.stage == 'backtest' and future.empty):
        raise ValueError('Insufficient training/future data; no training started')
    manifest = input_manifest()
    spec = dict(version=PIPELINE_VERSION, stage=args.stage, reference_hashes=ref['hashes'],
                cutoff=str(cutoff), end=str(end), input_manifest=manifest, refine=args.refine, gates=GATES)
    if args.stage == 'update':
        pointer = read_json(V2_DIR / 'latest_development.json')
        selection = read_json(Path(pointer['folder']) / 'selection.json')
        spec['locked_selection'] = selection
        if cutoff < pd.Timestamp(pointer['end']):
            raise ValueError('Update cutoff precedes the already inspected development evaluation end; later evaluation would not be untouched')
    folder = V2_DIR / args.stage / fingerprint(spec)[:20]
    write_json(folder / 'spec.json', spec)
    frame_cache = folder / 'features.joblib'
    if frame_cache.exists():
        train, future = joblib.load(frame_cache)
    else:
        train, future = build_frames(universe, train, future)
        save_joblib(frame_cache, (train, future))
    bounds = boundaries(train)
    if args.stage == 'backtest':
        future = future.loc[~future.duplicate_group.isin(train.duplicate_group)].reset_index(drop=True)
        if future.empty:
            raise ValueError('No unseen listing-observed groups for backtest; no training started')
    final_train = apply_boundaries(train, bounds)
    if args.stage == 'backtest':
        selection_path = folder / 'selection.json'
        selection = read_json(selection_path) if selection_path.exists() else develop(folder, train, ref, args.refine)
    winner = selection['selected']
    recipe = selection['candidates'][winner]
    payload = final_fit(folder / winner, final_train, recipe, cutoff)
    payload.update(bounds=bounds, reference_folder=str(ref['folder']), reference_hashes=ref['hashes'],
                   train_groups=train.duplicate_group.tolist(), recipe=recipe,
                   input_contract=frozen_input_contract(manifest, cache), training_rows=len(final_train))
    if input_manifest() != manifest:
        raise RuntimeError('Inputs changed during training. Do not publish this candidate; restart with stable inputs.')
    save_joblib(folder / 'model18.joblib', payload)
    if args.stage == 'update':
        write_json(V2_DIR / 'latest_update.json', {'folder': str(folder), 'cutoff': str(cutoff), 'model_sha256': digest(folder / 'model18.joblib')})
        return {'folder': str(folder), 'training_rows': len(final_train), 'seconds': time.perf_counter()-started,
                'next': 'Wait for later observations, prepare only missing semantics, then evaluate. Model16 was not changed.'}
    inference_times, predictions = {}, {}
    for name, model in [('model16_corrected_input', ref['payload']), (winner, payload)]:
        tick = time.perf_counter()
        predictions[name] = predict(model, future)
        inference_times[name] = time.perf_counter()-tick
    for name in ('compatible_inherited', 'recent_inherited'):
        r = dict(selection['candidates'][name], weights=selection['inherited_weights'])
        ablation = final_fit(folder / name, final_train, r, cutoff)
        ablation['weights'] = selection['inherited_weights']
        predictions[name + '_fixed_weights'] = predict(ablation, future)
    legacy_rows = universe[universe.logical_id.isin(future.logical_id)].copy()
    legacy_clock = features(legacy_rows, universe, prediction_clock='first')
    legacy_clock = legacy_clock.set_index('logical_id').loc[future.logical_id].reset_index()
    predictions['model16_first_clock_diagnostic'] = predict(ref['payload'], legacy_clock)
    predictions['past_event_median_baseline'] = future.event_prior_sold_median.fillna(final_train.price.median()).to_numpy()
    report = comparison(future, predictions, winner, bounds, train.duplicate_group, True)
    report.update(population=counts, cutoff=str(cutoff), end=str(end), elapsed_seconds=time.perf_counter()-started,
                  reference_hashes=ref['hashes'], frozen_selection=selection,
                  inference_seconds_for_same_rows=inference_times)
    for name, values in predictions.items():
        future['prediction_' + name] = values
    atomic_csv(folder / 'predictions.csv', future)
    write_json(folder / 'report.json', report)
    write_json(V2_DIR / 'latest_development.json', {'folder': str(folder), 'cutoff': str(cutoff), 'end': str(end)})
    return {'folder': str(folder), 'metrics': report['metrics'], 'checks': report['checks'],
            'development_only': True, 'elapsed_seconds': report['elapsed_seconds']}


def evaluate(args):
    pointer = read_json(V2_DIR / 'latest_update.json')
    folder = Path(pointer['folder'])
    if digest(folder / 'model18.joblib') != pointer['model_sha256']:
        raise ValueError('Saved Model18 update changed')
    payload = joblib.load(folder / 'model18.joblib')
    input_audit = verify_future_inputs(payload['input_contract'])
    evaluation_manifest = input_audit['input_manifest'] if input_audit else input_manifest()
    ref = reference(payload['reference_folder'])
    if ref['hashes'] != payload['reference_hashes']:
        raise ValueError('Frozen Model16 reference changed')
    universe, latest = snapshots()
    cutoff = pd.Timestamp(payload['cutoff'])
    end = observation_deadline(args.end, latest, '--end')
    if args.cutoff or end > latest or end <= cutoff:
        raise ValueError('Evaluation cutoff is fixed in the model. Require cutoff < end <= latest.')
    clean = basic_clean(universe)
    future = clean[clean.timestamp_valid & clean.prediction_at.gt(cutoff) & clean.prediction_at.le(end)
                   & clean.label_observed_at.le(end) & ~clean.logical_id.isin(payload['train_ids'])]
    overlap = reference_overlap(future, ref)
    quarantined = int(overlap.sum())
    future = future.loc[~overlap].copy()
    future = future.loc[future.seen_listing].copy()
    if future.empty:
        return {'training_executed': False, 'future_rows': 0, 'message': 'No eligible later sold observations yet'}
    semantic, _ = semantics_check(future)
    if semantic_errors(semantic):
        raise ValueError('; '.join(semantic_errors(semantic)))
    output = folder / 'evaluations' / fingerprint({'end': str(end), 'inputs': evaluation_manifest})[:20]
    if (output / 'report.json').exists():
        report = read_json(output / 'report.json')
        return {'folder': str(output), 'metrics': report['metrics'], 'checks': report['checks'],
                'training_executed': False, 'reused_saved_evaluation': True}
    frame = features(future, universe).reset_index(drop=True)
    frame = frame.loc[~frame.duplicate_group.isin(payload['train_groups'])].reset_index(drop=True)
    if frame.empty:
        return {'training_executed': False, 'future_rows': 0, 'message': 'No unseen listing-observed text groups yet'}
    predictions = {'model16_corrected_input': predict(ref['payload'], frame), 'model18': predict(payload, frame),
                   'past_event_median_baseline': frame.event_prior_sold_median.fillna(joblib.load(folder / 'features.joblib')[0].price.median()).to_numpy()}
    previous = list((folder / 'evaluations').glob('*/report.json'))
    report = comparison(frame, predictions, 'model18', payload['bounds'], payload['train_groups'], False)
    report.update(cutoff=str(cutoff), end=str(end), previous_evaluations=len(previous), training_executed=False,
                  reference_training_overlap_quarantined=quarantined, input_audit=input_audit)
    if input_audit and input_audit['changes']:
        report['manual_metadata_updated'] = True
        report['historical_manual_availability_verified'] = False
        report['eligible_for_manual_adoption_review'] = False
        report['manual_update_note'] = 'Comparison uses identical updated manual inputs. Historical availability of those facts is unverified; do not claim prospective deployment validation.'
    if previous:
        report['eligible_for_manual_adoption_review'] = False
        report['repeated_evaluation_warning'] = 'Overlapping results may already be known; exploratory monitoring only.'
    for name, values in predictions.items():
        frame['prediction_' + name] = values
    if input_manifest() != evaluation_manifest:
        raise RuntimeError('Inputs changed during evaluation. Retry with stable files; no report saved.')
    atomic_csv(output / 'predictions.csv', frame)
    write_json(output / 'report.json', report)
    write_json(V2_DIR / 'latest_evaluation.json', {'folder': str(output)})
    return {'folder': str(output), 'metrics': report['metrics'], 'checks': report['checks'], 'training_executed': False}


def results():
    for name in ('latest_evaluation.json', 'latest_development.json'):
        path = V2_DIR / name
        if path.exists():
            folder = Path(read_json(path)['folder'])
            report = read_json(folder / 'report.json')
            return {'folder': str(folder), 'metrics': report['metrics'], 'checks': report['checks'],
                    'eligible_for_manual_adoption_review': report['eligible_for_manual_adoption_review']}
    return {'message': 'No v2 result exists yet. Run preflight first.'}
