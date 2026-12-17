"""Independently reconstruct price and demand outcomes from verified endpoints.

The sale price is the final recorded public quote, not a transaction amount.
Do not import this module into a pre-origin forecast process.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from registration import ROOT, read, sha

VALIDATION = ROOT / 'decision_support_models/future_validation'
sys.path.insert(0, str(VALIDATION))
from demand_observations import ActiveObservationIndex
from holdout_endpoint_audit import fresh_active
from observation import coverage_records, inventory_poll_complete
from snapshot_inputs import canonical_frame, identity_map, load_raw

WINDOWS = (1, 3, 5, 7)


def proof(folder):
    path = folder / 'snapshot_evidence.json'
    digest, meta = sha(path), read(path)
    actual = {p.name for p in folder.glob('observation_*.jsonl')}
    expected = {p for p in meta['evidence_hashes'] if p.startswith('observation_')}
    if not re.fullmatch(r'[0-9a-f]{40}', meta['commit']) or not expected or actual != expected:
        raise ValueError('Expected dated observation logs from exactly one verified saved version')
    return path, digest, meta['commit']


def local(value):
    return pd.Timestamp(value).tz_localize('Asia/Tokyo')


def terminal(row):
    if row.status == 'sold' and row.observation_state == 'sold_confirmed':
        at = row.sold_at
        if (row.sold_at_source == 'transition_observed' and pd.notna(at)
                and row.last_observed_at >= at):
            return 1, at
    if row.status == 'deleted' and row.observation_state == 'deleted_confirmed':
        at = row.last_observed_at
        if pd.notna(at):
            return 2, at
    return -1, pd.NaT


def current_price(row):
    value = pd.to_numeric(row.price, errors='coerce')
    count = pd.to_numeric(row.quantity, errors='coerce')
    if (str(getattr(row, 'is_price_on_request', '')).lower() in {'true', '1'}
            or getattr(row, 'price_source', '') == 'on_request'
            or not np.isfinite(value) or value <= 0
            or not np.isfinite(count) or count < 1 or count != int(count)):
        return np.nan
    # The scraper stores pricePerTicket; do not divide this column by quantity.
    return float(value)


def usable_polls(records):
    for record in records:
        if record.get('schema_version') == 'event_poll_v3' and inventory_poll_complete(record):
            # v3 supplies the same proven enumeration the v2 index requires.
            yield {**record, 'schema_version': 'event_poll_v2'}
        else:
            yield record


def outcome_tables(initial, future, records, start, end, slot, *, development_scopes=None):
    if end < start + pd.Timedelta(days=max(WINDOWS)):
        raise ValueError('Collect a full seven days before constructing outcomes')
    # The natural cohort must be fixed using only source bytes. The outcome-side
    # map can join later alias rotations, but must not remove source rows.
    origin_ids=identity_map([initial])
    source = fresh_active(canonical_frame(initial,origin_ids), start)
    source.attrs = {}
    if source.empty:
        raise ValueError('No fresh source cohort')
    identities = identity_map([initial, future])
    pairs = [identities[f'{event}|ticket:{ticket}'] for event, ticket in
             zip(source.event_id, source.ticket_id)]
    collisions = {k for k, n in Counter(pairs).items() if n > 1}
    later = canonical_frame(future, identities).set_index('logical_id', verify_integrity=True)
    later.attrs = {}
    index = ActiveObservationIndex(usable_polls(records), identities, cutoff=end,
                                   wanted=set(pairs) - collisions)
    price_rows, demand_rows = [], []
    demand_reasons = {str(h):Counter() for h in WINDOWS}
    price_reasons = Counter()
    for asof, key in zip(source.itertuples(index=False), pairs):
        base = {'slot':slot, 'event_id':asof.event_id, 'ticket_id':asof.ticket_id}
        row = later.loc[key] if key not in collisions and key in later.index else None
        code, at = (-1, pd.NaT) if row is None else terminal(row)
        sale_deadline = min(start+pd.Timedelta(days=7),asof.performance_at) if (
            pd.notna(asof.performance_at)) else start+pd.Timedelta(days=7)
        sold = code == 1 and start < at <= sale_deadline
        quote = current_price(row) if sold else np.nan
        initial_quantity=pd.to_numeric(asof.quantity,errors='coerce')
        final_quantity=pd.to_numeric(row.quantity,errors='coerce') if sold else np.nan
        same_quantity=(np.isfinite(initial_quantity) and initial_quantity>=1
                       and initial_quantity==final_quantity)
        if not sold:
            price_reasons['no_confirmed_in_window_sale'] += 1
        elif not same_quantity:
            price_reasons['unknown_or_changed_ticket_count'] += 1
            quote=np.nan
        elif not np.isfinite(quote):
            price_reasons['missing_or_nonpublic_unit_quote'] += 1
        price_rows.append(dict(base, outcome=quote, observed_outcome_at=local(at) if np.isfinite(quote) else pd.NaT))
        for days in WINDOWS:
            deadline = start + pd.Timedelta(days=days)
            state, effective = -1, pd.NaT
            reason = None
            if pd.notna(asof.performance_at) and asof.performance_at <= deadline:
                reason = 'performance_not_after_horizon'
            elif key in collisions:
                reason = 'ambiguous_identity'
            elif row is None:
                reason = 'no_linked_outcome_row'
            else:
                if code in (1,2) and start < at <= deadline:
                    state, effective = code, at
                else:
                    seen = index.active_after(key, deadline)
                    listing = row.status == 'listing' and row.observation_state == 'active' and (
                        deadline <= row.last_observed_at <= min(end, deadline+pd.Timedelta(hours=2)))
                    # A poll after a terminal event does not prove continued
                    # listing. Unproven historical sold/deleted timestamps are
                    # not a basis for calling a terminal state either.
                    contradictory = row.status in ('sold','deleted') and (
                        (code < 0) or at <= deadline)
                    dated_active = seen is not None and (code < 0 or seen < at)
                    if not contradictory and (listing or dated_active):
                        state, effective = 0, deadline
                    else:
                        reason = ('terminal_evidence_unconfirmed_or_inconsistent' if contradictory
                                  else 'no_dated_active_poll_within_two_hours')
            if reason is not None:
                demand_reasons[str(days)][reason] += 1
            demand_rows.append(dict(base, horizon_days=days, outcome=state,
                                    observed_outcome_at=local(effective) if state >= 0 else pd.NaT))
    report = {
        'source_rows':len(source), 'ambiguous_source_keys':sum(k in collisions for k in pairs),
        'active_enumeration':index.audit,
        'demand_unknown_by_reason':{h:dict(c) for h,c in demand_reasons.items()},
        'price_unknown_by_reason':dict(price_reasons)}
    rows=(pd.DataFrame(price_rows),pd.DataFrame(demand_rows),report)
    if development_scopes is None:
        return rows
    from evaluation_overlap import mask_learning_overlap
    exclusions, overlap_audit=mask_learning_overlap(source,origin_ids,identities,development_scopes)
    report['development_overlap']=overlap_audit
    return (*rows,exclusions)


def build(source, target, slot, *, include_alternative=False, development_scopes=None):
    if type(slot) is not int or not 1 <= slot <= 5:
        raise ValueError('Expected a slot in the registered five-origin evaluation')
    evidence = [proof(folder) for folder in (source,target)]
    initial, future = load_raw(source), load_raw(target)
    start, end = (pd.Timestamp(frame.last_observed_at.max()) for frame in (initial,future))
    if pd.isna(start) or pd.isna(end):
        raise ValueError('Snapshot time missing')
    records=coverage_records([target])
    px,demand,audit,*extras=outcome_tables(initial,future,records,start,end,slot,
                                         development_scopes=development_scopes)
    if include_alternative:
        from alternative_endpoints import from_verified_inputs
        alt, alt_audit = from_verified_inputs(initial,future,records,target,read(evidence[1][0]),
                                               start,end,slot)
        audit['alternative'] = alt_audit
    if any(sha(p) != h for p,h,_ in evidence):
        raise ValueError('Endpoint evidence changed during reconstruction')
    report = dict(audit, slot=slot, observed_origin_jst=local(start).isoformat(),
         verified_through_jst=local(end).isoformat(), evidence={str(p):h for p,h,_ in evidence},
         commits=[commit for _,_,commit in evidence], price_confirmed=int(px.outcome.notna().sum()),
         demand_counts={str(h):{str(k):int(v) for k,v in f.outcome.value_counts().items()}
                        for h,f in demand.groupby('horizon_days')})
    if include_alternative:
        report['alternative']['outcome_counts']={str(h):{str(k):int(v) for k,v in f.outcome.value_counts().items()}
                                                  for h,f in alt.groupby('horizon_days')}
        return px,demand,alt,report,*extras
    return px,demand,report,*extras


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','target','report'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--slot', type=int, required=True)
    parser.add_argument('--include-alternative', action='store_true')
    args = parser.parse_args()
    *_, report = build(args.source.resolve(), args.target.resolve(), args.slot,
                       include_alternative=args.include_alternative)
    report['status'] = 'readiness_only_not_linked_to_a_sealed_origin'
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
