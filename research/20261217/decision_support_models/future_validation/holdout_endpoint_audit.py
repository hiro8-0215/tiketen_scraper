"""Audit two immutable Git-backed endpoints before running model inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from coverage_diagnostics import audit_event_coverage
from demand_observations import ActiveObservationIndex, label_with_active_evidence
from fit_first_common import HORIZONS
from observation import coverage_records, snapshot_end
from progress import atomic_json
from snapshot_inputs import canonical_frame, identity_map, load_raw
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent


def materialize(source, target):
    raw_s, raw_t = load_raw(source), load_raw(target)
    identities = identity_map([raw_s, raw_t])
    return canonical_frame(raw_s, identities), canonical_frame(raw_t, identities), identities


def fresh_active(source, cutoff):
    time = source['perf_time'].astype(str).str.extract(r'(\d{1,2})(?::(\d{2}))?')
    day = pd.to_datetime(source.perf_date, errors='coerce').dt.normalize()
    hours = pd.to_numeric(time[0], errors='coerce').fillna(23).clip(0, 23)
    minutes = pd.to_numeric(time[1], errors='coerce').fillna(59).clip(0, 59)
    event = day + pd.to_timedelta(hours, unit='h') + pd.to_timedelta(minutes, unit='m')
    valid = (source.status.eq('listing') & source.observation_state.eq('active')
             & source.last_observed_at.between(cutoff - pd.Timedelta(hours=2), cutoff)
             & (event.isna() | event.gt(cutoff)))
    return source.loc[valid].assign(performance_at=event.loc[valid])


def price_readiness(source, target, cutoff, end):
    found = source.set_index('logical_id')[['ticket_id', 'raw_description', 'price', 'quantity']].join(
        target[['status', 'observation_state', 'sold_at_source', 'sold_at', 'price', 'quantity']],
        how='inner', rsuffix='_after', validate='one_to_one')
    initial_price = pd.to_numeric(found.price, errors='coerce')
    price = pd.to_numeric(found.price_after, errors='coerce')
    sold = (found.status.eq('sold') & found.observation_state.eq('sold_confirmed')
            & found.sold_at_source.eq('transition_observed') & found.sold_at.gt(cutoff)
            & found.sold_at.le(end))
    usable = sold & price.gt(0) & initial_price.gt(0) & found.raw_description.str.strip().ne('')
    return {'visibly_listed_then_confirmed_sold': int(sold.sum()),
            'positive_prices_and_initial_text': int(usable.sum()),
            'sale_price_at_most_5000': int((usable & price.le(5000)).sum()),
            'changed_price_between_saved_versions': int((usable & price.ne(initial_price)).sum()),
            'changed_quantity_between_saved_versions': int((usable & found.quantity.ne(found.quantity_after)).sum()),
            'scope': 'Observed posted prices, not payment amounts, and before model-specific exclusions.'}


def audit(source, target):
    sources, targets, identities = materialize(source, target)
    start, end = snapshot_end(sources), snapshot_end(targets)
    if pd.isna(start) or pd.isna(end) or end <= start:
        raise ValueError('No chronological verified observation interval')
    initial = fresh_active(sources, start)
    final = targets.set_index('logical_id', verify_integrity=True)
    records = coverage_records([target])
    index = ActiveObservationIndex(records, identities, cutoff=end, wanted=set(initial.logical_id))
    by_event = {key: [] for key in initial.event_id.unique()}
    for r in records:
        if r.get('event_id') in by_event:
            by_event[r['event_id']].append(r)
    counts = {}
    for h in HORIZONS:
        deadline = start + pd.Timedelta(days=h)
        matured = deadline <= end
        eligible = initial.loc[initial.performance_at.isna() | initial.performance_at.gt(deadline)]
        coverage = [audit_event_coverage(recs, event, start, deadline)
                    for event, recs in by_event.items()
                    if event in set(eligible.event_id)]
        events = {r['event_id'] for r in coverage if r['inventory_certified']}
        labels = Counter()
        if matured:
            for row in eligible.itertuples(index=False):
                after = final.loc[row.logical_id] if row.logical_id in final.index else None
                labels[label_with_active_evidence(row, after, start, h, index, row.logical_id)] += 1
        counts[str(h)] = {'matured': bool(matured), 'calendar_deadline_jst': str(deadline),
                          'eligible_performance_rows': len(eligible), 'inventory_covered_events': len(events),
                          'inventory_covered_rows': int(eligible.event_id.isin(events).sum()),
                          'demand_labels': {str(k): labels[k] for k in (-1, 0, 1, 2)} if matured else None,
                          'event_coverage': coverage}
    return {'source_jst': str(start), 'target_jst': str(end),
            'active_at_source': len(initial), 'events_at_source': int(initial.event_id.nunique()),
            'observation_polls': len(records), 'positive_inventory_polls': index.audit,
            'price': price_readiness(initial, final, start, end), 'horizons': counts}


def run(source, target):
    manifests = {}
    hashes = {}
    for folder in [source, target]:
        path = folder / 'snapshot_evidence.json'
        hashes[str(path)] = file_hash(path)
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if not re.fullmatch(r'[0-9a-f]{40}', manifest['commit']):
            raise ValueError('An immutable Git-backed endpoint is required')
        manifests[str(folder)] = manifest
        actual_logs = {p.name for p in folder.glob('observation_*.jsonl')}
        declared_logs = {n for n in manifest['evidence_hashes'] if n.startswith('observation_')}
        if actual_logs != declared_logs:
            raise ValueError('Observation files are not exactly the manifest set')
    contract = {'manifests': hashes, 'source_commit': manifests[str(source)]['commit'],
                'target_commit': manifests[str(target)]['commit'],
                'arrival_scope': manifests[str(target)].get('arrival_scope')}
    result = audit(source, target)
    if any(file_hash(p) != digest for p, digest in hashes.items()):
        raise ValueError('Snapshot manifest changed during audit; re-run on finalized inputs')
    result['contract'] = contract
    result['training_executed'] = False
    result['model_evaluation_executed'] = False
    result['scope'] = 'Readiness only; inventory coverage does not establish the true alternative label.'
    path = HERE / 'artifacts' / 'future_holdout_audit' / fingerprint('readiness', contract)[:20] / 'report.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, result)
    print(json.dumps({'report': str(path), 'source_jst': result['source_jst'],
                      'target_jst': result['target_jst'], 'price': result['price'],
                      'horizons': {h: {k: v for k, v in obj.items() if k != 'event_coverage'}
                                   for h, obj in result['horizons'].items()}}, ensure_ascii=False, indent=2))
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.target.resolve())
