"""Positive, dated inventory evidence for horizon-local demand labels.

An absent ID is never a negative observation. Complete absence classification
is unnecessary for IDs explicitly enumerated as active by a successful v2 poll.
"""
from bisect import bisect_left
import pandas as pd

LABEL_VERSION = 'demand_endpoint_with_dated_active_v2'


class ActiveObservationIndex:
    def __init__(self, records, identities=None, *, cutoff=None, wanted=None):
        self.times = {}
        self.cutoff = pd.Timestamp(cutoff) if cutoff is not None else None
        self.audit = {'accepted_polls': 0, 'rejected_polls': 0}
        identities = identities or {}
        wanted = set(wanted) if wanted is not None else None
        for record in records:
            ids = record.get('api_active_ids')
            event = record.get('event_id')
            stamp = record.get('observed_at_utc')
            try:
                when = pd.Timestamp(stamp)
                valid = (record.get('schema_version') == 'event_poll_v2'
                         and record.get('api_fetch_complete') is True
                         and isinstance(event, str) and bool(event)
                         and isinstance(ids, list) and all(isinstance(i, str) and i for i in ids)
                         and len(ids) == len(set(ids))
                         and type(record.get('api_active_count')) is int
                         and len(ids) == record['api_active_count']
                         and pd.notna(when) and when.tzinfo is not None)
                if not valid:
                    raise ValueError('Unproven active enumeration')
                when = when.tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
                if self.cutoff is not None and when > self.cutoff:
                    continue
            except (ValueError, TypeError, OverflowError):
                self.audit['rejected_polls'] += 1
                continue
            self.audit['accepted_polls'] += 1
            for ticket in ids:
                key = str(event) + '|ticket:' + ticket
                logical = identities.get(key, key)
                if wanted is None or logical in wanted:
                    self.times.setdefault(logical, set()).add(when)
        self.times = {key: sorted(values) for key, values in self.times.items()}

    def active_after(self, logical_id, deadline, max_lag_hours=2):
        """A positive observation at/just after the endpoint, never inferred."""
        deadline = pd.Timestamp(deadline)
        times = self.times.get(logical_id, ())
        pos = bisect_left(times, deadline)
        if pos < len(times) and times[pos] <= deadline + pd.Timedelta(hours=max_lag_hours):
            return times[pos]
        return None


def label_with_active_evidence(initial, later, start, horizon, active_index=None, logical_id=None):
    from observation import demand_label
    base = demand_label(initial, later, start, horizon)
    if base >= 0 or later is None or active_index is None:
        return base
    deadline = pd.Timestamp(start) + pd.Timedelta(days=int(horizon))
    # A conflicting earlier terminal timestamp must not be overwritten by a
    # positive poll. Keep unknown for manual audit, including legacy labels.
    terminal = (later.get('sold_at') if later.get('status') == 'sold'
                else later.get('last_observed_at') if later.get('status') == 'deleted' else None)
    if pd.notna(terminal) and pd.Timestamp(terminal) <= deadline:
        return -1
    return 0 if active_index.active_after(logical_id, deadline) is not None else -1


def repair_saved_labels(frame, later, active_index, cutoff):
    """Reuse frozen features/groups; change only unknown, mature active labels."""
    result = frame.copy()
    changes = {}
    for h in [1, 3, 5, 7]:
        column = f'state_{h}d'
        deadline = result.landmark_at + pd.Timedelta(days=h)
        candidates = result.index[result[column].eq(-1) & deadline.le(pd.Timestamp(cutoff))
                                  & (result.performance_at.isna() | result.performance_at.gt(deadline))]
        changed = 0
        for i in candidates:
            row = result.loc[i]
            final = later.loc[row.ticket_id] if row.ticket_id in later.index else None
            value = label_with_active_evidence(row, final, row.landmark_at, h, active_index, row.ticket_id)
            if value == 0:
                result.loc[i, column] = 0
                changed += 1
        changes[str(h)] = changed
    result.attrs['demand_label_version'] = LABEL_VERSION
    return result, changes
