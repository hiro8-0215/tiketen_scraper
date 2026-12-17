"""Detect first-observation bursts without treating them as real listing creation."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from registration import read, sha

MIN_EVENT_ROWS = 20
BURST_SHARE = .5
MAX_FIRST_AGE_HOURS = 2


def safe_created_date(raw, observed_at):
    # This is a parseability/availability audit, not proof of API completeness.
    v = pd.to_numeric(raw,errors='coerce')
    seconds = v.where(v.lt(1e11),v/1000)
    cap = int(pd.Timestamp(observed_at,tz='Asia/Tokyo').timestamp())
    valid = seconds.between(1577836800,cap)
    seconds = seconds.where(valid,0).astype('int64')
    return pd.to_datetime(seconds,unit='s',utc=True).where(valid).dt.tz_convert('Asia/Tokyo').dt.tz_localize(None)


def audit(frame):
    at = pd.Timestamp(frame.landmark_at.iloc[0])
    if not frame.landmark_at.eq(at).all() or at.tzinfo is not None:
        raise ValueError('One normalized source clock required')
    first = pd.to_datetime(frame.first_observed_at,errors='coerce').where(lambda t:t.le(at))
    created = safe_created_date(frame.created_at_unix,at)
    verified = created.notna() & first.notna() & created.le(first)
    frame = frame.assign(_fresh=first.ge(at-pd.Timedelta(hours=MAX_FIRST_AGE_HOURS)),
                         _bin=first.dt.floor('15min'), _usable_created=verified)
    fresh = frame.loc[frame._fresh]
    by_event = {}
    for event,part in frame.groupby('event_id',sort=False):
        counts = part.loc[part._fresh,'_bin'].value_counts()
        peak = int(counts.max()) if len(counts) else 0
        share = peak/len(part)
        verified_fraction = float(part._usable_created.mean())
        by_event[str(event)] = {'listings':len(part),'peak_recent_15m_first_observations':peak,
                               'fraction_in_peak':share,'usable_created_fraction':verified_fraction,
                               'risk_unconfirmed_observation_burst':
                                   len(part)>=MIN_EVENT_ROWS and share>=BURST_SHARE and verified_fraction<.8}
    untrusted = {e for e,v in by_event.items() if v['risk_unconfirmed_observation_burst']}
    counts = fresh._bin.value_counts()
    return {'origin_jst':str(at),'rows':len(frame),'fresh_first_seen':len(fresh),
            'largest_recent_15m_bin':int(counts.max()) if len(counts) else 0,
            'copy_of_listing_creation_certified':False,
            'plausible_creation_time_at_or_before_first_observed':int(verified.sum()),
            'flagged_events':len(untrusted),
            'listings_in_flagged_events':int(frame.event_id.astype(str).isin(untrusted).sum()),
            'events':by_event}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=[]
    for folder in args.pack:
        frame=folder/'features.joblib'
        check=sha(frame)
        if check!=read(folder/'report.json')['features_sha256']:
            raise ValueError('Frozen features differ from archive')
        result.append({'sha256':check,**audit(joblib.load(frame))})
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
