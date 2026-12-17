"""Measure development surveillance gaps from a pinned GitHub observation ledger.

No master, sale/delete labels, change ledger, predicted probabilities or raw
files are retained. This is not eligibility, outcome or prospective evidence.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path

import pandas as pd

from alternative_endpoints import GAP, bound_poll
from demand_inventory_evidence import complete_polls, poll_clock
from endpoint_labels import WINDOWS, local
from registration import timestamp

from capture_future_holdout import OBS, api_tree_entries, dated_files, remote_reader
from evidence_jsonl import decode_records
from observation import inventory_poll_complete


def timed_poll_records(records, start, through, metadata):
    """Only retain clocks, counts and allowlisted failure codes, never IDs."""
    allowed = {'empty_inventory_unverified','event_poll_failed'}
    for row in records:
        when = poll_clock(row.get('observed_at_utc'))
        event = row.get('event_id')
        if isinstance(event,str) and event and pd.notna(when) and start-GAP<=when<=through:
            if not row.get('api_fetch_complete'):
                reason = row.get('failure_reason')
                state = reason if isinstance(reason,str) and reason in allowed else 'api_not_complete'
            elif row.get('schema_version') in ('event_poll_v2','event_poll_v3') and inventory_poll_complete(row):
                state = 'completed_active_inventory_record'
            elif row.get('public_status_checks',{}).get('active'):
                state = 'active_public_offer_not_in_api'
            else:
                state = 'active_inventory_not_certified'
            metadata[event].append((when,state))
        yield row


def assess(records, start, through):
    if not start < through <= start + pd.Timedelta(days=7) + GAP:
        raise ValueError('Audit must cover one bounded development window (at most 7 days + 2 hours)')
    meta=defaultdict(list)
    annotated=timed_poll_records(records,start,through,meta)
    polls, conflicts, ignored = complete_polls(annotated, None, through, earliest=start-GAP)
    time_to_events=defaultdict(set)
    for event,inventories in polls.items():
        for at in inventories:
            time_to_events[at].add(event)
    all_clocks=sorted(time_to_events)
    totals = {str(h):Counter() for h in WINDOWS}
    events = {}
    for event, inventories in sorted(polls.items()):
        times = sorted(inventories)
        left = bisect_right(times, start)-1
        if left < 0 or not inventories[times[left]]:
            continue
        windows = {}
        for h in WINDOWS:
            deadline = start + pd.Timedelta(days=h)
            right = bisect_left(times, deadline)
            chain = times[left:right+1]
            longest = max(zip(chain,chain[1:]),key=lambda interval:interval[1]-interval[0],default=None)
            largest = longest[1]-longest[0] if longest else pd.Timedelta(0)
            conflict_end = chain[-1] if right < len(times) else through
            clashing = any(chain[0] <= at <= conflict_end for at in conflicts[event])
            if deadline > through:
                status = 'calendar_not_mature'
            elif clashing:
                status = 'contradictory_complete_inventories'
            elif largest > GAP:
                status = 'gap_over_two_hours'
            elif not bound_poll(times,start,deadline):
                status = 'missing_poll_at_or_after_deadline'
            else:
                status = 'cadence_covered_only'
            totals[str(h)][status] += 1
            evidence=None
            if longest and largest>GAP:
                lo,hi=longest
                between=all_clocks[bisect_right(all_clocks,lo):bisect_left(all_clocks,hi)]
                other=set().union(*(time_to_events[t] for t in between)) - {event}
                evidence={'before_jst':local(lo).isoformat(),'after_jst':local(hi).isoformat(),
                          'other_events_observed_between':len(other),
                          'attempts_for_same_event':dict(Counter(state for at,state in meta.get(event,())
                                                               if lo<at<hi))}
            windows[str(h)] = {'status':status,'largest_observed_gap_minutes':round(largest.total_seconds()/60,2),
                               'complete_poll_at_or_after_deadline':right<len(times),
                               'longest_gap_evidence':evidence}
        events[event] = {'source_poll_jst':local(times[left]).isoformat(),
                         'event_site_ids_at_source_poll':len(inventories[times[left]]),
                         'last_complete_poll_jst':local(times[-1]).isoformat(),
                         'windows':windows}
    return {'status':'development_only_inventory_cadence',
            'source_jst':local(start).isoformat(),'through_jst':local(through).isoformat(),
            'events_with_nonempty_fresh_source_polls':len(events),
            'horizons':{h:dict(counts) for h,counts in totals.items()},'events':events,
            'excluded_polls':ignored,'outcome_labels_read':False,'untouched_test_used':False,
            'ticket_equivalence_or_forecast_ready':False}


def audit(commit, origin, through):
    begin, end = (pd.Timestamp(timestamp(value)).tz_convert('Asia/Tokyo').tz_localize(None)
                  for value in (origin,through))
    if not begin < end <= begin + pd.Timedelta(days=7) + GAP:
        raise ValueError('Request a pre-designated development window no larger than 7 days + 2 hours')
    utc = lambda jst: local(jst).tz_convert('UTC').date()
    entries = api_tree_entries(commit)
    groups = dated_files(entries, OBS, utc(begin-GAP), utc(end))
    names = [name for group in groups.values() for name in group]
    reader = remote_reader(commit, entries)
    result = assess((row for name in names for row in decode_records(reader(name),name)),begin,end)
    return {**result,'commit':commit,'observation_blobs':{name:entries[name] for name in names}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--origin',required=True)
    parser.add_argument('--through',required=True)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(args.commit,args.origin,args.through)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in {'events','observation_blobs'}},indent=2))
