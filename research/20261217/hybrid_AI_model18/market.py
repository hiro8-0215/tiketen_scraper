"""Exact as-of aggregates with sorted indexes, not per-row history scans."""
import numpy as np
import pandas as pd


def add_market_features(rows, history, universe, clock):
    rows = rows.copy()
    fields = ['event_listings_seen_before','event_prior_sold_count','event_prior_sold_mean',
              'event_prior_sold_median','event_prior_sold_logmean','recent_sold_count',
              'recent_sold_shrunk_mean']
    for field in fields:
        rows[field] = np.nan
    for event, idx in rows.groupby('event_id').groups.items():
        h = history.loc[history.event_id.eq(event)].sort_values('label_observed_at')
        times = h.label_observed_at.to_numpy(dtype='datetime64[ns]')
        query = rows.loc[idx, clock].to_numpy(dtype='datetime64[ns]')
        prices = h.price.to_numpy(float)
        # Strictly before prediction, so equal-time labels are never consumed.
        count = np.searchsorted(times, query, side='left')
        start = np.searchsorted(times, query - np.timedelta64(14, 'D'), side='left')
        sums = np.r_[0., np.cumsum(prices)]
        logs = np.r_[0., np.cumsum(np.log1p(prices))]
        medians = np.r_[np.nan, pd.Series(prices).expanding().median().to_numpy()]
        listing = universe.loc[universe.event_id.eq(event), clock].dropna().sort_values().to_numpy(dtype='datetime64[ns]')
        recent = count - start
        prior_median = medians[count]
        values = [np.searchsorted(listing, query, side='left'), count,
                  np.divide(sums[count], count, out=np.full(len(count), np.nan), where=count>0),
                  prior_median,
                  np.divide(logs[count], count, out=np.full(len(count), np.nan), where=count>0),
                  recent, (sums[count]-sums[start]+10*prior_median)/(recent+10)]
        for field, value in zip(fields, values):
            rows.loc[idx, field] = value
    return rows
