"""Attach temporally cross-fitted price predictions without guessing listing identity."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from registration import sha, read

FEATURES = ['market_reference_oof', 'ask_relative_to_oof']
ROW_KEY = ['landmark_at', 'event_id', 'ticket_id']


def checked_bridge(folder):
    report = read(folder/'report.json')
    path = folder/'temporal_forecasts.joblib'
    if sha(path) != report['outputs'][path.name] or report['status'] != 'development_only':
        raise ValueError('Cannot verify chronological reference prices')
    forecasts = joblib.load(path)
    then = {pd.Timestamp(row['origin_jst']): pd.Timestamp(row['max_training_label_observed_jst'])
            for row in report['folds']}
    if set(then) != set(forecasts.origin) or not all(train < origin for origin, train in then.items()):
        raise ValueError('Bridge fit was not strictly earlier than its forecast')
    return forecasts


def attach(frame, forecasts, price_column='past_market'):
    """Prefer the source code; use exact known aliases only as fallback.

    Exclude ambiguous canonical keys. An uncovered row is explicitly missing,
    never silently filled by a same-row price model or the listed asking price.
    """
    if frame[ROW_KEY].isna().any().any() or frame.duplicated(ROW_KEY).any():
        raise ValueError('Duplicate or null decision identities')
    if forecasts[['origin','event_id','ticket_id']].isna().any().any():
        raise ValueError('Null reference identities')
    if not np.isfinite(forecasts[price_column]).all() or (forecasts[price_column] <= 0).any():
        raise ValueError('Invalid cross-fitted reference prices')
    src = forecasts.set_index(['origin','event_id','ticket_id'], verify_integrity=True)[price_column]
    alias_cols = ['origin','event_id','physical_id']
    canonical = forecasts.loc[~forecasts.duplicated(alias_cols, keep=False)]
    canon = canonical.set_index(alias_cols, verify_integrity=True)[price_column]
    raw = frame.get('source_ticket_id', frame.ticket_id)
    key0 = pd.MultiIndex.from_arrays([frame.landmark_at, frame.event_id, raw])
    logical = pd.MultiIndex.from_frame(frame[ROW_KEY])
    v0 = src.reindex(key0).to_numpy()
    v1 = canon.reindex(logical).to_numpy()
    if ((np.isfinite(v0) & np.isfinite(v1)) & ~np.isclose(v0, v1, rtol=0, atol=1e-9)).any():
        raise ValueError('Source and canonical reference joins disagree')
    price = np.where(np.isfinite(v0), v0, v1)
    return frame.assign(market_reference_oof=price,
                        ask_relative_to_oof=(frame.price.to_numpy(float)/price))


def report_matches(paths, forecasts):
    result = {}
    for p in paths:
        frame = attach(joblib.load(p), forecasts)
        hit = frame.market_reference_oof.notna()
        summary = frame[['landmark_at']].assign(matched=hit).groupby('landmark_at').matched.agg(['size','sum'])
        result[str(p)] = {'input_sha256': sha(p), 'by_origin':
                          {str(k): {'total': int(row['size']), 'matched': int(row['sum'])}
                           for k, row in summary.iterrows()}}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bridge', type=Path, required=True)
    p.add_argument('--frame', type=Path, action='append', required=True)
    args = p.parse_args()
    print(json.dumps(report_matches(args.frame, checked_bridge(args.bridge)), indent=2))
