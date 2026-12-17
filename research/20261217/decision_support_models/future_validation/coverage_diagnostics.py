"""Explain failed coverage certification without weakening label rules."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pandas as pd
from observation import inventory_poll_complete, coverage_records, covered
from progress import atomic_json


def invalid_inventory_reasons(record):
    if inventory_poll_complete(record):
        return []
    if record.get('schema_version') not in {'event_poll_v2', 'event_poll_v3'}:
        return ['legacy_complete_not_true']
    reasons = []
    if record.get('api_fetch_complete') is not True:
        reasons.append('api_fetch_not_complete')
    ids, count = record.get('api_active_ids'), record.get('api_active_count')
    if (not isinstance(count, int) or isinstance(count, bool) or count < 0
            or not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids)
            or (isinstance(ids, list) and len(set(map(str, ids))) != count)
            or (isinstance(ids, list) and len(ids) != count)):
        reasons.append('active_id_count_invalid')
    required = {'shareCode', 'status', 'pricePerTicket', 'quantity', 'description'}
    if count != 0 and not required.issubset(record.get('api_ticket_keys', [])):
        reasons.append('required_api_fields_missing')
    if record.get('public_status_checks', {}).get('active', 0):
        reasons.append('public_active_missing_from_api')
    return reasons or ['inventory_not_certified']


def audit_event_coverage(records, event, start, end, max_gap_hours=2):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end <= start:
        raise ValueError('Coverage end must follow start')
    all_times, valid_times, reasons = set(), set(), Counter()
    malformed = 0
    for record in records:
        if record.get('event_id') != event:
            continue
        try:
            stamp = (pd.Timestamp(record['observed_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None)
                     if record.get('observed_at_utc') else pd.Timestamp(record['observed_at']))
            if pd.isna(stamp):
                raise ValueError('NaT')
            stamp = stamp.floor('s')
        except (KeyError, ValueError, TypeError):
            malformed += 1
            continue
        all_times.add(stamp)
        if inventory_poll_complete(record):
            valid_times.add(stamp)
        elif start <= stamp <= end:
            reasons.update(invalid_inventory_reasons(record))
    def chain_info(times):
        times = sorted(times)
        left, right = [t for t in times if t <= start], [t for t in times if t >= end]
        chain = [t for t in times if (left[-1] if left else start) <= t
                 <= (right[0] if right else end)]
        gaps = [{'from_jst': str(a), 'to_jst': str(b),
                 'hours': (b-a).total_seconds()/3600}
                for a, b in zip(chain, chain[1:])
                if b-a > pd.Timedelta(hours=max_gap_hours)]
        return {'observations_in_window': sum(start <= t <= end for t in times),
                'left_boundary_observed': bool(left), 'right_boundary_observed': bool(right),
                'gaps_over_limit': gaps}
    valid = chain_info(valid_times)
    certified = (not malformed and valid['left_boundary_observed']
                 and valid['right_boundary_observed'] and not valid['gaps_over_limit'])
    return {'event_id': event, 'start_jst': str(start), 'end_jst': str(end),
            'max_gap_hours': max_gap_hours, 'inventory_certified': bool(certified),
            'valid_inventory': valid, 'all_recorded_polls': chain_info(all_times),
            'invalid_inventory_reasons': dict(reasons), 'malformed_timestamps': malformed,
            'interpretation': 'Recorded evidence only; missing polls are never fabricated.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-folder', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.run_folder/'manifest.json').read_text(encoding='utf-8'))
    result = []
    for pair in manifest.get('label_readiness', []):
        source, target = Path(pair['source']), Path(pair['target'])
        predictions = list(args.run_folder.glob('*/alternative_all.csv'))
        if len(predictions) != 1:
            raise ValueError('Use a single-pair validation run for this coverage audit')
        events = sorted(pd.read_csv(predictions[0], usecols=['event_id']).event_id.unique())
        records = coverage_records([source, target])
        indexed = {event: [r for r in records if r.get('event_id') == event] for event in events}
        start = pd.Timestamp(pair['prediction_time_jst'])
        for h in manifest.get('evaluation_horizons_days') or [1, 3, 5, 7]:
            result.extend(dict(horizon_days=h, **audit_event_coverage(indexed[e], e, start,
                          start+pd.Timedelta(days=h))) for e in events)
    atomic_json(args.output, {'training_executed': False, 'label_rules_changed': False,
                             'events_by_horizon': result})
    print(json.dumps({'report': str(args.output), 'event_horizons': len(result),
                      'certified': sum(r['inventory_certified'] for r in result)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
