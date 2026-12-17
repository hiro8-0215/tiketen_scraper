"""Align source-only candidate and comparator outputs without dropping source rows."""
import pandas as pd

KEYS = ['event_id', 'ticket_id']
HORIZONS = (1, 3, 5, 7)


def validate(frame, keys):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError('Missing or duplicate source key')
    if frame.ticket_id.astype(str).str.contains(r'\|(?:created|ticket):').any():
        raise ValueError('A prospective cohort requires original site IDs')


def align(source, forecast, columns, *, horizons=False):
    """Missing predictions remain missing; never interpret them as a zero."""
    keys = KEYS+(['horizon_days'] if horizons else [])
    base = source[KEYS].copy()
    validate(base, KEYS)
    validate(forecast, keys)
    if base.empty or not columns or set(columns)&set(keys):
        raise ValueError('Require a natural cohort and forecast fields')
    if any(c.startswith(('true_', 'observed_outcome', 'outcome', 'future_')) for c in forecast):
        raise ValueError('Outcome fields cannot enter the source-time forecast')
    if horizons:
        base = base.merge(pd.DataFrame({'horizon_days':HORIZONS}),how='cross')
        hs = forecast.groupby(KEYS).horizon_days.agg(frozenset)
        if not hs.map(lambda values: values==frozenset(HORIZONS)).all():
            raise ValueError('Any forecasted listing needs all prespecified horizons')
    out = base.merge(forecast[keys+list(columns)],on=keys,how='outer',
                     validate='one_to_one',indicator=True)
    if out._merge.eq('right_only').any():
        raise ValueError('Forecast contains a listing outside the origin')
    return out.drop(columns='_merge')
