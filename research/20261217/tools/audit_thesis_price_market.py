"""Compare frozen Model16 to a sale-price median keyed by the public event slug."""
import argparse
import csv
import json
from pathlib import Path
import re

import pandas as pd

from audit_thesis_evaluation import PRICE, ROOT, check, read, regression, sha


def archived_events(data_root, targets, cutoff, *, snapshot=None):
    """Recover only unambiguous sold ID/price matches in snapshots at or before cutoff."""
    matches = {key: set() for key in targets}
    stages = {key: set() for key in targets}
    used = []
    required = {'ticket_id', 'event_id', 'last_observed_at', 'status', 'price'}
    for path in sorted(data_root.glob('data_*/*_master.csv' if snapshot is None else f'{snapshot}/*_master.csv')):
        m = re.fullmatch(r'data_(\d{1,2})_(\d{1,2})', path.parent.name)
        if not m or (int(m[1]), int(m[2])) > (cutoff.month, cutoff.day):
            continue
        with path.open(encoding='utf-8-sig', newline='') as source:
            rows = csv.DictReader(source)
            if not required.issubset(rows.fieldnames or []):
                raise ValueError(f'Missing identity or observation data in {path}')
            for row in rows:
                ticket = row['ticket_id']
                if ticket not in targets or row['status'] != 'sold' or not row['event_id']:
                    continue
                clock = pd.to_datetime(row['last_observed_at'], errors='coerce')
                if pd.isna(clock) or clock > cutoff:
                    continue
                try:
                    price = float(row['price'])
                except (ValueError, TypeError):
                    continue
                if targets[ticket] is None or price == targets[ticket]:
                    matches[ticket].add(row['event_id'])
                    date, tm, venue = (row.get(k, '').strip() for k in ('perf_date','perf_time','venue'))
                    if re.fullmatch(r'\d{4}-\d\d-\d\d',date) and re.fullmatch(r'\d{1,2}:\d\d',tm) and venue:
                        stages[ticket].add((row['event_id'],date,tm.zfill(5),venue))
        used.append(path)
    return matches, stages, used


def recover_events(population, matches):
    inferred = population.logical_ticket_id.str.extract(r'^created:(.+)\|\d+$', expand=False)
    result = []
    for ticket, hint in zip(population.ticket_id, inferred):
        evidence = matches[ticket]
        if pd.notna(hint) and evidence and hint not in evidence:
            raise ValueError(f'Frozen identity conflicts with historical event: {ticket}')
        result.append(hint if pd.notna(hint) else (next(iter(evidence)) if len(evidence) == 1 else None))
    return result


def stage_keys(frame, stages):
    return [next(iter(s)) if len(s := {x for x in stages[ticket] if x[0] == ev}) == 1 else None
            for ticket, ev in zip(frame.ticket_id, frame.event_id)]


def predict_event_median(fit, test, *, stage=False):
    if fit.empty or set(fit.ticket_id).intersection(test.ticket_id):
        raise ValueError('Benchmark requires a nonempty, disjoint fitting population')
    median = test.event_id.map(fit.groupby('event_id').true_price.median())
    if stage:
        same = test.stage_key.map(fit.groupby('stage_key').true_price.median())
        return same.fillna(median).fillna(fit.true_price.median()), same.notna()
    return median.fillna(fit.true_price.median()), median.notna()


def comparison(frame, y, model):
    def delta(rows):
        return float(((rows[model]-rows[y]).abs()-(rows['benchmark']-rows[y]).abs()).mean())

    events = frame.event_id.dropna().unique()
    matched = frame.loc[frame.event_median_available]
    leave_one = {s: delta(frame.loc[frame.event_id.ne(s)]) for s in sorted(events) if frame.event_id.ne(s).any()}
    return {'rows': len(frame), 'identified_event_slugs': len(events),
            'event_metadata_unresolved': int(frame.event_id.isna().sum()),
            'event_median_rows': len(matched), 'global_fallback_rows': len(frame)-len(matched),
            'model16': regression(frame[y], frame[model]), 'event_or_global_median': regression(frame[y], frame.benchmark),
            'delta_model_minus_baseline_yen': delta(frame),
            'delta_with_event_median_only_yen': delta(matched) if len(matched) else None,
            'leave_one_event_out_delta_range_yen': [min(leave_one.values()), max(leave_one.values())] if leave_one else None,
            'event_rows': {str(k): int(v) for k, v in frame.event_id.value_counts().items()}}


def run(output):
    baseline, population, metrics, predictions, later_metrics, later = [PRICE/name for name in (
        'incremental_baseline.json', 'incremental_baseline_population.csv', 'evaluation_model16.json',
        'oof_predictions_model16.csv', 'incremental_evaluation/latest_evaluation.json',
        'incremental_evaluation/latest_predictions.csv')]
    receipt, report, future_report = map(read, (baseline, metrics, later_metrics))
    cutoff = pd.Timestamp(receipt['training_cutoff'])
    if (receipt['dataset_fingerprint'] != report['dataset_fingerprint'] or receipt['oof_sha256'] != sha(predictions)
            or cutoff != pd.Timestamp(future_report['training_cutoff']) or cutoff.year != 2026):
        raise ValueError('The predictions and clocks must match the frozen thesis model')
    x = pd.read_csv(predictions, dtype={'ticket_id': str})
    ids = pd.read_csv(population, dtype=str)
    if (len(x) != 9353 or len(x) != len(ids) or set(x.ticket_id) != set(ids.ticket_id)
            or ids.logical_ticket_id.duplicated().any() or not sorted(x.fold.unique()) == list(range(5))):
        raise ValueError('Unexpected training roster, identity collision, or fold')
    x = x.merge(ids, on='ticket_id', validate='one_to_one')
    matches, stages, sources = archived_events(ROOT/'tiketen_date_data', dict(zip(x.ticket_id, x.true_price)), cutoff)
    x['event_id'] = recover_events(x, matches)
    x['stage_key'] = stage_keys(x, stages)
    def nested(stage):
        for fold, group in x.groupby('fold'):
            prices, seen = predict_event_median(x.loc[x.fold.ne(fold)], group, stage=stage)
            x.loc[group.index, 'benchmark'] = prices
            x.loc[group.index, 'event_median_available'] = seen
        x['event_median_available'] = x.event_median_available.astype(bool)
        return comparison(x, 'true_price', 'pred_primary')

    score_oof, score_oof_stage = nested(False), nested(True)
    check(score_oof['model16']['mae_yen'], report['candidates']['global_convex_ensemble']['mae_yen'], '9,353 baseline')
    f = pd.read_csv(later, dtype={'ticket_id': str, 'logical_ticket_id': str, 'event_id': str})
    f = f.loc[f.strict_future.eq(True)].copy()
    if (len(f) != 279 or f.logical_ticket_id.isna().any() or f.logical_ticket_id.duplicated().any()
            or set(f.logical_ticket_id).intersection(x.logical_ticket_id)
            or not pd.to_datetime(f.first_observed_at).gt(cutoff).all()):
        raise ValueError('Latest rows must be disjoint from the frozen training cohort')
    f['benchmark'], f['event_median_available'] = predict_event_median(x, f)
    score_future = comparison(f, 'price', 'prediction')
    check(score_future['model16']['mae_yen'], future_report['strict_future_metrics']['mae_yen'], '279 baseline')
    # Endpoint metadata only; do not use the scored price to select a stage key.
    if future_report['latest_snapshot'] != 'data_9_7':
        raise ValueError('Unexpected endpoint for the 279-row archived evaluation')
    endpoint = pd.Timestamp(future_report['evaluated_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None)
    _, end_stages, end_sources = archived_events(ROOT/'tiketen_date_data', dict.fromkeys(f.ticket_id), endpoint,
                                                snapshot=future_report['latest_snapshot'])
    if not end_sources:
        raise ValueError('Missing endpoint stage metadata')
    f['stage_key'] = stage_keys(f, end_stages)
    f['benchmark'], f['event_median_available'] = predict_event_median(x, f, stage=True)
    score_future_stage = comparison(f, 'price', 'prediction')
    for part in (score_oof_stage, score_future_stage):
        part['same_stage_median_rows'] = part.pop('event_median_rows')
        part['fallback_rows'] = part.pop('global_fallback_rows')
        part['delta_with_same_stage_median_only_yen'] = part.pop('delta_with_event_median_only_yen')
        part['stage_event_or_global_median'] = part.pop('event_or_global_median')
    result = {'schema': 'thesis_price_event_median_v2', 'training_cutoff': cutoff.isoformat(),
              'oof': score_oof, 'strict_future': score_future,
              'oof_stage': score_oof_stage, 'strict_future_stage': score_future_stage,
              'same_stage_is_event_slug_date_start_time_and_venue': True,
              'unique_archive_sold_id_price_matches': sum(len(events) == 1 for events in matches.values()),
              'inputs_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                                dict.fromkeys([baseline, population, metrics, predictions, later_metrics, later,
                                               *sources, *end_sources])},
              'research_only': True, 'training_executed': False, 'new_holdout': False}
    with output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    r = run(parser.parse_args().output)
    for name in ('oof', 'strict_future'):
        data = r[name]
        print(name, {k: data[k] for k in ('rows', 'event_median_rows', 'global_fallback_rows',
                'event_metadata_unresolved', 'delta_model_minus_baseline_yen',
                'delta_with_event_median_only_yen', 'leave_one_event_out_delta_range_yen')},
              'baseline MAE', data['event_or_global_median']['mae_yen'])
        print(name+' same stage',r[name+'_stage']['same_stage_median_rows'],
              'baseline MAE',r[name+'_stage']['stage_event_or_global_median']['mae_yen'],
              'delta same stage only',r[name+'_stage']['delta_with_same_stage_median_only_yen'])
