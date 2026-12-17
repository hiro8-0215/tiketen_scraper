"""Separate discovery bursts from inventoried stock using only pre-origin polls."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
from pathlib import Path
import sys

import joblib
import pandas as pd

from observed_burst import audit
from origin_cohort import validate
from registration import ROOT, read, sha

sys.path.insert(0,str(ROOT/'decision_support_models/future_validation'))
from evidence_jsonl import read_records
from observation import inventory_poll_complete

GAP=pd.Timedelta(hours=2)
WINDOWS=(1,3,7)


def poll_clock(value):
    try:
        at=pd.Timestamp(value)
        if pd.isna(at) or at.utcoffset()!=pd.Timedelta(0):
            return pd.NaT
        return at.tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
    except (ValueError,TypeError,OverflowError):
        return pd.NaT


def complete_polls(records, events, origin, *, earliest=None):
    by_event={e:{} for e in (events or ())}
    conflicts={e:set() for e in by_event}
    reasons=Counter()
    for row in records:
        event=row.get('event_id')
        if not isinstance(event,str) or not event or (events is not None and event not in events):
            continue
        at=poll_clock(row.get('observed_at_utc'))
        if pd.isna(at):
            reasons['untrusted_poll_clock']+=1
            continue
        if at>origin:
            reasons['ignored_post_origin_poll']+=1
            continue
        if earliest is not None and at<earliest:
            continue
        if row.get('schema_version') not in ('event_poll_v2','event_poll_v3') or not inventory_poll_complete(row):
            reasons['not_complete_active_inventory']+=1
            continue
        by_event.setdefault(event,{})
        conflicts.setdefault(event,set())
        if at in conflicts[event]:
            continue
        ids=frozenset(row['api_active_ids'])
        previous=by_event[event].get(at)
        if previous is not None and previous!=ids:
            conflicts[event].add(at)
            del by_event[event][at]
            reasons['conflicting_complete_inventories']+=1
        else:
            by_event[event][at]=ids
    return by_event,conflicts,dict(reasons)


def lookback(ordered, conflicts, origin, days):
    start=origin-pd.Timedelta(days=days)
    left=bisect_right(ordered,start)-1
    if left<0:
        return 'no_complete_poll_at_window_start'
    chain=ordered[left:]
    if origin-chain[-1]>GAP:
        return 'latest_complete_poll_stale'
    if any(chain[0]<=at<=origin for at in conflicts):
        return 'conflicting_complete_inventory'
    if any(b-a>GAP for a,b in zip(chain,chain[1:])):
        return 'gap_over_two_hours'
    return ''


def classify_first(ticket, when, observed, ordered, earliest, conflicts):
    if pd.isna(when):
        return 'missing_first_observed_clock'
    if ticket in earliest and earliest[ticket]<when:
        return 'same_id_seen_in_earlier_complete_poll'
    if ticket not in observed.get(when,()):
        return 'first_seen_id_not_witnessed_at_that_poll'
    idx=bisect_left(ordered,when)-1
    if idx<0 or when-ordered[idx]>GAP:
        return 'first_seen_with_no_recent_prior_inventory'
    if any(ordered[idx]<at<when for at in conflicts):
        return 'first_seen_after_conflicting_inventory'
    # "New among observed complete inventories", not time of seller creation.
    return 'new_to_inventory_since_previous_complete_poll'


def assess(frame,records):
    validate(frame,['event_id','ticket_id'])
    source=audit(frame)
    origin=pd.Timestamp(source['origin_jst'])
    flags=source['events']
    observed,conflicts,record_stats=complete_polls(records,set(flags),origin)
    details,sums={},Counter()
    for event,rows in frame.groupby('event_id',sort=False):
        event=str(event)
        listed=observed[event]
        order=sorted(listed)
        earliest={}
        for stamp in order:
            for key in listed[stamp]:
                earliest.setdefault(key,stamp)
        ending_ids=listed[order[-1]] if order and origin-order[-1]<=GAP else ()
        summary=Counter(classify_first(str(row.ticket_id),pd.Timestamp(row.first_observed_at),
                                       listed,order,earliest,conflicts[event]) for row in rows.itertuples(index=False))
        common=int(rows.ticket_id.astype(str).isin(ending_ids).sum())
        history={str(h):lookback(order,conflicts[event],origin,h) for h in WINDOWS}
        burst=flags[event]['risk_unconfirmed_observation_burst']
        details[event]={'listings':len(rows),'burst_flag':burst,'last_complete_poll_matches':common,
                        'complete_distinct_polls':len(order),'first_complete_poll_jst':str(order[0]) if order else None,
                        'last_complete_poll_jst':str(order[-1]) if order else None,
                        'coverage_blockers_by_window':history,'first_seen_evidence':dict(summary)}
        sums['source_rows']+=len(rows)
        if burst:
            sums['burst_listings']+=len(rows)
            sums['burst_listings_with_latest_inventory_match']+=common
            sums.update({f'burst_{k}':v for k,v in summary.items()})
            for h in WINDOWS:
                if not history[str(h)]:
                    sums[f'burst_listings_in_complete_{h}d_history']+=len(rows)
    return {'source_jst':str(origin),'summary':dict(sums),'events':details,'poll_audit':record_stats,
            'new_id_does_not_certify_seller_creation':True,'outcome_paths':[],
            'prediction_gate_changed':False,'adoption_verified':False}


def run(source,feature_pack):
    meta_path=source/'snapshot_evidence.json'
    digest=sha(meta_path)
    proof=read(meta_path)
    data=feature_pack/'features.joblib'
    meta=read(feature_pack/'report.json')
    if (meta['status']!='source_only_features' or meta['source_evidence_sha256']!=digest
            or meta['outcome_paths']!=[] or meta['features_sha256']!=sha(data)):
        raise ValueError('Feature evidence must match this source, without results')
    logs={p.name:p for p in source.glob('observation_*.jsonl')}
    declares={n:h for n,h in proof['evidence_hashes'].items() if n.startswith('observation_')}
    if not logs or set(logs)!=set(declares) or any(sha(logs[n])!=h for n,h in declares.items()):
        raise ValueError('Actual active inventory files differ from their verified receipt')
    frame=joblib.load(data)
    if not frame.landmark_at.eq(pd.Timestamp(meta['contract']['start_jst'])).all():
        raise ValueError('Feature clock differs from its receipt')
    report=assess(frame,(row for log in logs.values() for row in read_records(log)))
    if sha(meta_path)!=digest or any(sha(logs[n])!=h for n,h in declares.items()):
        raise ValueError('Observation receipts changed during the audit')
    return {'source_evidence_sha256':digest,'features_sha256':meta['features_sha256'],**report}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','features','output'):
        p.add_argument('--'+field,type=Path,required=True)
    a=p.parse_args()
    result=run(a.source,a.features)
    with a.output.open('x',encoding='utf-8') as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
        out.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='events'},ensure_ascii=False,indent=2))
