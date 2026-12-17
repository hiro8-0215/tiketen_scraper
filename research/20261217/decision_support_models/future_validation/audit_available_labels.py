"""Conservative evidence-label audit without LLM, fair-price inference or fitting.

Missing semantic hashes are excluded, never invented. Consequently a successful
label split audit is not a certificate that all model features are prepared.
These diagnostic frames must never be used as training matrices.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alternative_labels import AlternativeLabels
from audit_fit_labels import inventory_gaps
from fit_first_common import HORIZONS, aligned_audit, cohort_audit
from fit_first_runner import discover_sources, snapshot_guards
from observation import read_snapshot, snapshot_end, demand_label, coverage_records, arrival_records
from prepare_retraining import physical_cohorts, verify_inputs
from progress import Progress, atomic_json
from snapshot_inputs import pair_identities, prepare_snapshot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SEMANTIC = ROOT / 'semantic_feature_data/semantic_features.csv'
FIELDS = ['quantity', 'ticket_type', 'name_type', 'semantic_seat_level',
          'semantic_row_position', 'semantic_visibility']


def add_label_columns(raw, semantic):
    """Source-local fields only, with an explicit missing-semantic mask."""
    frame = raw.copy()
    frame.attrs = {}
    date = pd.to_datetime(frame.perf_date, errors='coerce').dt.normalize()
    time = frame.get('perf_time', pd.Series('', index=frame.index)).fillna('').astype(str)
    parts = time.str.extract(r'(?P<h>\d{1,2})(?::(?P<m>\d{2}))?')
    frame['performance_at'] = (date
        + pd.to_timedelta(pd.to_numeric(parts.h, errors='coerce').fillna(23).clip(0, 23), unit='h')
        + pd.to_timedelta(pd.to_numeric(parts.m, errors='coerce').fillna(59).clip(0, 59), unit='m'))
    description = frame.raw_description.fillna('').astype(str)
    frame['text_hash'] = description.map(lambda s: hashlib.sha256(s.strip().encode()).hexdigest())
    normalized = description.str.replace(r'\s+', '', regex=True).str.lower()
    normalized = normalized.where(normalized.ne(''), 'ticket:' + frame.ticket_id.astype(str))
    frame['duplicate_group'] = normalized.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
    frame = frame.merge(semantic, on='text_hash', how='left', validate='many_to_one')
    frame['_semantic_known'] = frame[FIELDS[3:]].notna().all(axis=1)
    for column in ('quantity', 'price'):
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    for column in ('ticket_type', 'name_type'):
        frame[column] = frame[column].replace('', np.nan)
    return frame


def fresh_active(frame, moment):
    return frame[frame.status.eq('listing') & frame.observation_state.eq('active')
                 & frame.last_observed_at.ge(moment - pd.Timedelta(hours=2))
                 & (frame.performance_at.isna() | frame.performance_at.gt(moment))].copy()


def candidate_population(frame):
    """Same sale-time quarantine and positive-price rule as model loaders."""
    transitions = frame.status.eq('sold') & frame.sold_at_source.eq('transition_observed') & frame.sold_at.notna()
    counts = frame.loc[transitions, 'sold_at'].value_counts()
    spikes = counts.index[(counts >= 50) & (counts / max(len(frame), 1) > .05)]
    unknown_sold = frame.status.eq('sold') & (~transitions | frame.sold_at.isin(spikes))
    return frame[frame.price.gt(0) & ~unknown_sold & frame._semantic_known].copy()


def audit(target, output, explicit=None):
    from run_retraining import check_target
    _, end = check_target(target)
    if explicit:
        sources = [(path, check_target(path)[1]) for path in explicit]
        rejected = []
        if any(moment >= end for _, moment in sources):
            raise ValueError('Source must be earlier than outcome snapshot')
    else:
        sources, rejected = discover_sources(target, '2026-09-27 23:22:43', end)
    semantic_path = SEMANTIC
    semantic = pd.read_csv(semantic_path, dtype={'text_hash': str})
    if semantic.text_hash.duplicated().any() or not semantic.semantic_schema_version.eq('target_free_semantic_v1').all():
        raise ValueError('Invalid semantic hashes/schema')
    # Parse-error rows cannot supply evidence of seat comparability.
    semantic = semantic[~semantic.semantic_source.eq('parse_error')][['text_hash', *FIELDS[3:]]]
    guards = {str(semantic_path.resolve()): hashlib.sha256(semantic_path.read_bytes()).hexdigest()}
    for folder in [target, *[path for path, _ in sources]]:
        guards.update(snapshot_guards(folder))
    output.mkdir(parents=True, exist_ok=False)
    progress = Progress(output / 'progress.json')
    atomic_json(output / 'status.json', {'status': 'running', 'training_executed': False})
    try:
        identities = pair_identities([target, *[p for p, _ in sources]])
        normalized_target = prepare_snapshot(target, output / 'inputs/target')
        later = read_snapshot(normalized_target, identities).set_index('logical_id')
        target_frame = add_label_columns(later.reset_index(), semantic)
        sightings = arrival_records(normalized_target, identities)
        records = coverage_records([normalized_target])
        frames = {'demand': [], 'alternative': []}
        details = []
        for i, (source, _) in enumerate(sources):
            print(f'[source {i+1}/{len(sources)}] {source}', flush=True)
            normalized = prepare_snapshot(source, output / f'inputs/source_{i}')
            raw = read_snapshot(normalized, identities)
            moment = snapshot_end(raw)
            active = fresh_active(add_label_columns(raw, semantic), moment)
            active['landmark_at'] = moment
            demand = active.copy()
            ids = dict(zip(raw.ticket_id, raw.logical_id))
            for h in HORIZONS:
                deadline = moment + pd.Timedelta(days=h)
                labels = []
                for row in demand.itertuples(index=False):
                    r = pd.Series(row._asdict())
                    key = ids.get(row.ticket_id)
                    final = later.loc[key] if key in later.index else None
                    label = demand_label(r, final, moment, h) if end >= deadline else -1
                    if pd.notna(row.performance_at) and row.performance_at < deadline:
                        label = -1
                    labels.append(label)
                demand[f'state_{h}d'] = labels
            frames['demand'].append(demand)
            source_known = active[active._semantic_known & active.price.gt(0)].copy()
            arrivals = later[~later.index.isin(set(raw.logical_id))].copy()
            candidates = candidate_population(target_frame)
            candidates = candidates[candidates.ticket_id.isin(arrivals.ticket_id)]
            labeler = AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, progress)
            for h in HORIZONS:
                labels, savings = labeler.for_horizon(source_known, h)
                source_known[f'alternative_{h}d'] = labels if end >= moment + pd.Timedelta(days=h) else -1
                source_known[f'potential_savings_{h}d'] = savings
            frames['alternative'].append(source_known)
            details.append({'source': str(source), 'prediction_time_jst': str(moment),
                'active_source_rows': len(active), 'missing_source_semantics': int((~active._semantic_known).sum()),
                'unknown_target_semantics': int((~target_frame._semantic_known).sum()),
                'alternative_label_audit': labeler.audit,
                'coverage_issues': inventory_gaps(source, target)})
        reports = {}
        for kind in frames:
            frame = physical_cohorts(pd.concat(frames[kind], ignore_index=True), identities)
            reports[kind] = cohort_audit(frame, kind)
            for h, item in reports[kind]['horizons'].items():
                print(f'{kind} {h}d: rows={item.get("rows", 0)}, classes={item.get("classes", {})}, ok={item["ok"]}', flush=True)
        aligned = aligned_audit(reports)
        verify_inputs(guards)
        result = {'status': 'completed', 'training_executed': False, 'llm_executed': False,
            'model16_inference_executed': False, 'diagnostic_only': True,
            'training_ready': False, 'all_model_features_prepared': False,
            'label_splits_ok': all(r['ok'] for r in reports.values()) and aligned['ok'],
            'target': str(target), 'cutoff_jst': str(end), 'sources': details,
            'models': reports, 'aligned_policy_rows': aligned, 'ignored_sources': rejected,
            'input_hashes': guards,
            'limitations': ['Missing semantic hashes excluded, not imputed.',
                'Not a training matrix or a complete-feature readiness certificate.',
                'Unknown arrivals may block negatives. No price/coverage thresholds relaxed.']}
        atomic_json(output / 'readiness.json', result)
        atomic_json(output / 'status.json', {'status': 'completed', 'training_executed': False})
        progress.finish()
        print('Report: ' + str(output / 'readiness.json'), flush=True)
        return result
    except BaseException as error:
        progress.fail(error)
        atomic_json(output / 'status.json', {'status': 'failed', 'error': str(error), 'training_executed': False})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--source-dir', type=Path, action='append')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or HERE / 'artifacts' / ('evidence_label_audit_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    audit(args.data_dir.resolve(), output.resolve(), args.source_dir)
