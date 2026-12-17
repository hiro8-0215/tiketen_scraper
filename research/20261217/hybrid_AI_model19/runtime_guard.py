"""Fail closed on missing, stale or markedly shifted outcome-free inputs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Deliberately use fields available without a price regression or Qwen.
NUMERICS = ('price','quantity','days_until_event','market_active_count')
RATIO_NUMERICS = ('price','quantity','days_until_event','inventory_3d_turnover','inventory_3d_new_share')
MIN_DRIFT_BATCH = 100
MIN_EVENT_ROWS = 20
TAIL_LIMIT = .20


@dataclass(frozen=True)
class Gate:
    reasons: pd.Series
    shift: dict

    @property
    def serve(self):
        return self.reasons.eq('')


def valid_numeric(values, key):
    valid = np.isfinite(values)
    return valid & (values.between(0,1) if key in RATIO_NUMERICS[3:] else values.gt(0))


def profile_training(frame, fields=NUMERICS):
    """Store training quantiles, not samples or outcomes."""
    profile = {}
    if tuple(fields) not in (NUMERICS,RATIO_NUMERICS):
        raise ValueError('Unknown support feature contract')
    for col in fields:
        v = pd.to_numeric(frame[col], errors='coerce')
        valid = v[valid_numeric(v,col)]
        if len(valid) < MIN_DRIFT_BATCH:
            raise ValueError(f'Not enough training evidence to profile {col}')
        a,b=np.quantile(valid,[.005,.995])
        profile[col] = [float(a), float(b)]
    return profile


def gate(frame, support, observed_at, *, price_bridge_required=False):
    """A snapshot observation timestamp, not file mtime, is required per row."""
    fields = RATIO_NUMERICS if set(support)==set(RATIO_NUMERICS) else NUMERICS
    if set(support) != set(fields):
        raise ValueError('Supply the profile produced by the training cohort')
    keys = ['ticket_id','event_id','landmark_at']
    expected = {*fields, *keys, 'last_observed_at'}
    if price_bridge_required:
        expected |= {'market_reference_oof','ask_relative_to_oof'}
    if missing := expected - set(frame):
        raise ValueError(f'No complete inference schema: {sorted(missing)}')
    if not frame.index.is_unique or frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError('Inference keys must be present and unique')
    moment = pd.Timestamp(observed_at)
    last = pd.to_datetime(frame.last_observed_at,errors='coerce')
    origin = pd.to_datetime(frame.landmark_at,errors='coerce')
    if any(v is not None for v in (moment.tzinfo,last.dt.tz,origin.dt.tz)):
        raise ValueError('Use the verified normalized JST clock for all time fields')
    if pd.isna(moment):
        raise ValueError('Origin timestamp must be known')
    source_bad = ~(last.between(moment-pd.Timedelta(hours=2),moment) & origin.eq(moment))
    vals = {k: pd.to_numeric(frame[k],errors='coerce') for k in fields}
    bad_val = pd.Series(False,index=frame.index)
    for k,v in vals.items():
        bad_val |= ~valid_numeric(v,k)
    if price_bridge_required:
        for k in ('market_reference_oof','ask_relative_to_oof'):
            x = pd.to_numeric(frame[k],errors='coerce')
            bad_val |= ~(np.isfinite(x) & x.gt(0))
    reasons = pd.Series(np.select([source_bad,bad_val],['stale_or_unverified_source','missing_critical_input'],
                                  default=''),index=frame.index)
    shift = {}
    served = reasons.eq('')
    for key, (lo,hi) in support.items():
        if not np.isfinite([lo,hi]).all() or lo>hi:
            raise ValueError(f'Broken training profile: {key}')
        current = vals[key][served]
        outside = float((~current.between(lo,hi)).mean()) if len(current) else None
        shift[key] = {'outside_training_range': outside, 'checked_rows': len(current)}
    if served.sum()<MIN_DRIFT_BATCH:
        reasons.loc[served]='insufficient_rows_for_shift_check'
        return Gate(reasons,shift)
    # A large out-of-domain event must not turn another event's valid
    # forecasts into missing values. The overall coverage gate is separate.
    for event, rows in frame.loc[served].groupby('event_id', sort=False):
        if len(rows) < MIN_EVENT_ROWS:
            reasons.loc[rows.index] = 'insufficient_event_support'
            continue
        if any((~vals[k].loc[rows.index].between(lo,hi)).mean() > TAIL_LIMIT
               for k,(lo,hi) in support.items()):
            reasons.loc[rows.index] = 'distribution_shift'
    return Gate(reasons,shift)
