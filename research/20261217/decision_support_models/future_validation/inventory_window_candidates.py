"""Find potential holdouts using poll continuity, without reading outcomes."""
import argparse
from collections import defaultdict
from datetime import date
import json
from pathlib import Path

import pandas as pd

from capture_future_holdout import OBS, dated_files, remote_reader, tree_entries
from evidence_jsonl import decode_records
from fit_first_common import HORIZONS
from observation import inventory_poll_complete
from progress import atomic_json
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
MAX_GAP_HOURS = 2


def spans(times, max_gap_hours=MAX_GAP_HOURS):
    """Segments of contiguous certified polls, including both endpoints."""
    times = sorted(set(times))
    if not times:
        return []
    gap = pd.Timedelta(hours=max_gap_hours)
    start = previous = times[0]
    result = []
    for stamp in times[1:]:
        if stamp - previous > gap:
            result.append((start, previous))
            start = stamp
        previous = stamp
    result.append((start, previous))
    return result


def covered_events(by_event, origin, horizon):
    deadline = origin + pd.Timedelta(days=horizon)
    return sorted(event for event, intervals in by_event.items()
                  if any(first <= origin and last >= deadline for first, last in intervals))


def read_polls(names, read):
    by_event, attempted, accepted = defaultdict(list), 0, 0
    for name in names:
        data = read(name)
        for row in decode_records(data, name):
            attempted += 1
            event, stamp = row.get('event_id'), row.get('observed_at_utc')
            if not event or not stamp or not inventory_poll_complete(row):
                continue
            value = pd.Timestamp(stamp)
            if pd.isna(value) or value.tzinfo is None:
                raise ValueError(f'Expected dated timezone-aware observation: {name}')
            by_event[str(event)].append(value.tz_convert('Asia/Tokyo').tz_localize(None).floor('s'))
            accepted += 1
    return {event: spans(values) for event, values in by_event.items()}, attempted, accepted


def find_candidates(by_event, first, last, hours, horizons=HORIZONS):
    # Origin proposals are a fixed grid. We do not infer that a matching
    # snapshot exists or that negative outcomes can already be assigned.
    dates = pd.date_range(first, last, freq='D')
    return [{'origin_jst': str(origin), 'horizon_days': h,
             'event_count': len(events), 'events': events}
            for h in horizons for day in dates for hour in hours
            for origin in [day + pd.Timedelta(hours=hour)]
            for events in [covered_events(by_event, origin, h)]]


def run(clone, commit, first_utc, last_utc, first_origin, last_origin):
    entries = tree_entries(clone, commit)
    request = dated_files(entries, OBS, first_utc, last_utc)
    names = [name for group in request.values() for name in group]
    by_event, attempted, accepted = read_polls(names, remote_reader(commit, entries))
    grid = find_candidates(by_event, first_origin, last_origin, range(0, 24))
    counts = {str(h): max((r['event_count'] for r in grid if r['horizon_days'] == h), default=0)
              for h in HORIZONS}
    contract = {'source_commit': commit, 'observation_blobs': {name: entries[name] for name in names},
                'first_origin_jst': first_origin.isoformat(), 'last_origin_jst': last_origin.isoformat(),
                'max_gap_hours': MAX_GAP_HOURS, 'code_sha256': file_hash(Path(__file__))}
    path = HERE / 'artifacts' / 'inventory_window_candidates' / fingerprint('coverage_only', contract)[:20]
    path.mkdir(parents=True, exist_ok=True)
    result = {'contract': contract, 'status': 'coverage_audit_only',
              'poll_rows': attempted, 'eligible_inventory_rows': accepted, 'events': len(by_event),
              'max_covered_events_by_horizon': counts, 'candidate_grid': grid,
              'best_windows': {str(h): sorted([r for r in grid if r['horizon_days'] == h and r['event_count'] > 0],
                 key=lambda r: (-r['event_count'], r['origin_jst']))[:5] for h in HORIZONS},
              'sales_and_price_outcomes_read': 0,
              'limitations': 'Grid proposals, not confirmed snapshots or alternative negatives.'}
    atomic_json(path / 'report.json', result)
    print(json.dumps({'report': str(path / 'report.json'), 'poll_rows': attempted,
                      'valid': accepted, 'max_covered_events_by_horizon': counts,
                      'first_long': {str(h): result['best_windows'][str(h)][:1] for h in (5, 7)}},
                      ensure_ascii=False, indent=2))
    return path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clone', type=Path, required=True)
    p.add_argument('--commit', required=True)
    for name in ('first-utc', 'last-utc', 'first-origin', 'last-origin'):
        p.add_argument('--'+name, type=date.fromisoformat, required=True)
    args = p.parse_args()
    if args.first_origin > args.last_origin:
        p.error('first-origin must not follow last-origin')
    run(args.clone.resolve(), args.commit, args.first_utc, args.last_utc,
        args.first_origin, args.last_origin)
