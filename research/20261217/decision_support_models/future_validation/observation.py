"""Evidence rules shared by audit and frozen snapshot validation."""
from pathlib import Path
import numpy as np
import pandas as pd
from snapshot_inputs import load_raw, canonical_frame, pair_identities
from evidence_jsonl import read_records


def read_snapshot(folder, identities=None):
    return canonical_frame(load_raw(folder), identities or pair_identities([folder]))


def snapshot_end(frame):
    return frame.last_observed_at.max()


def coverage_records(folders):
    records = []
    for folder in folders:
        for path in Path(folder).glob('observation_*.jsonl'):
            records.extend(read_records(path))
    return records


def arrival_records(folder, identities=None):
    path = Path(folder) / 'arrival_evidence.jsonl'
    if not path.exists():
        return {}
    output = {}
    for record in read_records(path):
        key = (record['after'].get('event_id'), record['ticket_id'])
        output.setdefault(key, []).append(record)
    if identities is not None:
        # A public share-code alias is not a new physical offer. The earliest
        # evidence may be stored under the old code while the CSV uses its
        # current canonical code. Join only explicit identity links, never
        # price/text similarity, and keep event scope and original record IDs.
        physical = {}
        for (event, ticket), records in output.items():
            identity = identities.get(str(event) + '|ticket:' + str(ticket))
            if identity is not None:
                physical.setdefault(identity, []).extend(records)
        for key, identity in identities.items():
            if '|ticket:' not in key or identity not in physical:
                continue
            event, ticket = key.split('|ticket:', 1)
            output[(event, ticket)] = physical[identity]
    return output


def observed_arrival_price(row, records, start, deadline):
    """A first-seen cheaper offer must have a price and same text within window.

    Do not interpret changed final-snapshot text with earlier semantic values.
    Missing first-sighting evidence is unknown, not a certified non-arrival.
    """
    offers = observed_arrival_offers(row, records, start, deadline)
    return min(price for _, price in offers) if offers else np.nan


def observed_arrival_offers(row, records, start, deadline):
    """Dated, priced active observations; NOT proof a buyer could obtain it."""
    offers = []
    for r in records.get((row.event_id, row.ticket_id), []):
        when = pd.Timestamp(r['observed_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
        after = r['after']
        if not start < when <= deadline or after.get('observation_state') != 'active':
            continue
        if str(after.get('raw_description', '')).strip() != str(row.raw_description).strip():
            continue
        if str(after.get('quantity', '')) != str(row.get('quantity', '')) and pd.to_numeric(after.get('quantity'), errors='coerce') != pd.to_numeric(row.get('quantity'), errors='coerce'):
            continue
        price = pd.to_numeric(after.get('price'), errors='coerce')
        if pd.notna(price) and price > 0:
            offers.append((when, float(price)))
    return sorted(offers)


def dated_arrival_evidence(row, records, start, deadline):
    """First physical observation must be evidenced, not only a later alias."""
    if row.get('first_observed_source') != 'scrape_observed':
        return []
    first = pd.Timestamp(row.first_observed_at).floor('s')
    if not start < first <= deadline:
        return []
    evidence = []
    for record in records.get((row.event_id, row.ticket_id), []):
        when = pd.Timestamp(record['observed_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
        if start < when <= deadline:
            evidence.append((when, record['after']))
    if not evidence:
        return []
    when, initial = min(evidence, key=lambda entry: entry[0])
    # The collector stamps identity discovery before it appends the log (often
    # one second later). In UTC evidence the identity stamp is also UTC.
    stamp = initial.get('identity_first_observed_at')
    if stamp:
        try:
            identity_time = pd.Timestamp(stamp)
            identity_time = identity_time.tz_localize('UTC') if identity_time.tzinfo is None else identity_time
            identity_time = identity_time.tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
        except (ValueError, TypeError):
            return []
        if identity_time != first or when < first:
            return []
    elif when != first:
        return []
    return evidence


def price_on_request(after):
    flag = after.get('is_price_on_request')
    return (flag is True or (isinstance(flag, str) and flag.strip().lower() == 'true')) and after.get('price_source') == 'on_request'


def explicitly_unpriced_arrival(row, records, start, deadline):
    """Zero alone is not proof; any priced/unknown version prevents exclusion."""
    evidence = dated_arrival_evidence(row, records, start, deadline)
    if not evidence:
        return False
    for _, after in evidence:
        if not (after.get('observation_state') == 'active' and price_on_request(after)
                and pd.to_numeric(after.get('price'), errors='coerce') == 0):
            return False
    return True


def arrival_uncertainty_bounds(row, records, start, deadline):
    """Known initial quantities restrict which source offers can be comparable.

    Missing quantity is a wildcard. Never borrow quantity from the final CSV.
    Different observed quantities/prices are retained, not silently collapsed.
    """
    evidence = dated_arrival_evidence(row, records, start, deadline)
    if not evidence or min(evidence, key=lambda entry: entry[0])[1].get('observation_state') != 'active':
        return [(None, -np.inf)]
    bounds = []
    for _, after in evidence:
        state = after.get('observation_state')
        if state in {'sold_confirmed', 'deleted_confirmed', 'inactive', 'paused', 'expired', 'alias', 'cancelled'}:
            continue
        if state != 'active':
            return [(None, -np.inf)]
        quantity = pd.to_numeric(after.get('quantity'), errors='coerce')
        quantity = float(quantity) if pd.notna(quantity) and quantity > 0 and float(quantity).is_integer() else None
        price = pd.to_numeric(after.get('price'), errors='coerce')
        if price == 0 and price_on_request(after):
            continue
        floor = float(price) if pd.notna(price) and price > 0 and not price_on_request(after) else -np.inf
        bounds.append((quantity, floor))
    return bounds


def inventory_poll_complete(record):
    """Complete active offers, distinct from classifying old vanished offers.

    A bare API success flag is insufficient. v2 logs must contain validated
    active enumeration and the observable fields for comparable-price labels.
    Anonymous sold rows do not invalidate the active inventory enumeration.
    A public active offer missing from the API DOES invalidate it.
    """
    if record.get('schema_version') not in {'event_poll_v2', 'event_poll_v3'}:
        return record.get('complete') is True
    ids, count = record.get('api_active_ids'), record.get('api_active_count')
    fields = set(record.get('api_ticket_keys', []))
    required = {'shareCode','status','pricePerTicket','quantity','description'}
    return bool(record.get('api_fetch_complete') is True
        and isinstance(count,int) and not isinstance(count,bool) and count >= 0
        and isinstance(ids,list) and all(isinstance(i,str) and i for i in ids)
        and len(set(ids)) == len(ids) == count
        and (count == 0 or required.issubset(fields))
        and not record.get('public_status_checks', {}).get('active', 0))


def covered(records, event, start, end, max_gap_hours=2, purpose='state'):
    """Certify bounded poll coverage for the relevant observable target.

    Polling cannot rule out an offer posted and removed between polls.
    Inventory coverage concerns first-observed offers, not all seller creations.
    """
    if purpose not in {'state', 'inventory'}:
        raise ValueError('Unknown coverage purpose')
    def local_time(r):
        if r.get('observed_at_utc'):
            return pd.Timestamp(r['observed_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
        return pd.Timestamp(r['observed_at'])
    times = sorted(set(local_time(r) for r in records
        if r.get('event_id') == event and (inventory_poll_complete(r)
            if purpose == 'inventory' else r.get('complete') is True)))
    if not times:
        return False
    times = pd.DatetimeIndex(times)
    left = times[times <= start]
    right = times[times >= end]
    if not len(left) or not len(right):
        return False
    chain = times[(times >= left[-1]) & (times <= right[0])]
    return bool((np.diff(chain.asi8) <= pd.Timedelta(hours=max_gap_hours).value).all())


def demand_label(initial, later, start, horizon):
    deadline = start + pd.Timedelta(days=int(horizon))
    if later is None or pd.isna(later.last_observed_at):
        return -1
    # Listing confirmed at/after the deadline; no persistence past last sighting.
    state = later.get('observation_state', '')
    modern = 'observation_state' in later.index
    if later.status == 'listing' and later.last_observed_at >= deadline and (not modern or state == 'active'):
        return 0
    if later.status == 'sold' and later.get('sold_at_source', '') == 'transition_observed' and (not modern or state == 'sold_confirmed'):
        when = later.sold_at
        if pd.notna(when) and start < when <= deadline:
            return 1
    if later.status == 'deleted' and start < later.last_observed_at <= deadline and (not modern or state == 'deleted_confirmed'):
        return 2
    # A later outcome does not prove that the listing survived until deadline.
    return -1


def audit(folders):
    output = []
    for folder in folders:
        f = read_snapshot(folder)
        end = snapshot_end(f)
        events = []
        for event, part in f.groupby('event_id'):
            active = part[part.status.eq('listing')]
            events.append({'event_id':event, 'last_observed':str(part.last_observed_at.max()),
                'listing':len(active), 'stale_listing_over_24h':int((active.last_observed_at < end-pd.Timedelta(days=1)).sum()),
                'sold':int(part.status.eq('sold').sum())})
        output.append({'folder':str(folder), 'end':str(end), 'tickets':len(f), 'events':events})
    return output
