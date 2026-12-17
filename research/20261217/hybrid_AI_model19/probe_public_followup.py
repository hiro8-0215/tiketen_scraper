"""Read-only development diagnosis of fresh public code changes and first quotes.

Read only dated evidence from one pinned collection Git tree. A live detail
response proves the public state at lookup time, not the archived transition
time. No ID, ticket text, row label, forecast or training data is exported.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import URLError

import numpy as np
import pandas as pd

from alternative_endpoints import TERM_FIELDS, first_quote, local, variant
from demand_inventory_evidence import complete_polls, poll_clock
from remote_development_labels import CHANGES, OBS, dated_files, decode_records, pinned_endpoint
from import_evidence import change_log_records
from collection_evidence import fetch_public_ticket
from scraper import get_event_id_from_slug

MAX_STALENESS=pd.Timedelta(hours=2)
MAX_EVENTS, MAX_DROPPED, MAX_CONTROL = 3, 3, 1
VALID_CODE=re.compile(r'[A-Za-z0-9_-]{1,128}')


def archive_polls(records, events, now):
    clocks=[poll_clock(r.get('observed_at_utc')) for r in records]
    if not clocks or not any(pd.notna(t) for t in clocks):
        raise ValueError('No valid observation clock in pinned data')
    as_of=max(t for t in clocks if pd.notna(t))
    if not now-MAX_STALENESS<=as_of<=now:
        raise ValueError('Use a recent archive; old lookups cannot measure timely follow-up')
    return complete_polls(records,set(events),as_of,earliest=as_of-2*MAX_STALENESS)


def choose_for_followup(inventories, conflicts, now):
    selected={}
    for event,items in inventories.items():
        order=sorted(items)
        if len(order)<2:
            continue
        a,b=order[-2:]
        if not (now-MAX_STALENESS<=b<=now and b-a<=MAX_STALENESS
                and not any(a<=t<=b for t in conflicts[event])):
            continue
        old,new=items[a],items[b]
        def sample(values,n):
            valid=(v for v in values if VALID_CODE.fullmatch(v))
            return sorted(valid,key=lambda v:hashlib.sha256(v.encode('ascii')).digest())[:n]
        selected[event]={'before':a,'after':b,'previous':old,'current':new,
                         'dropped':sample(old-new,MAX_DROPPED),'retained':sample(old&new,MAX_CONTROL)}
    return selected


def lookup_category(detail, requested, event_id, current, additions):
    if detail is None:
        return 'public_null_still_unknown'
    if not isinstance(detail,dict) or detail.get('eventId')!=event_id:
        return 'unverified_event'
    code=detail.get('shareCode')
    if not isinstance(code,str) or not VALID_CODE.fullmatch(code):
        return 'unverified_public_code'
    status=detail.get('status')
    if not isinstance(status,str):
        return 'unverified_public_status'
    if status=='active' and detail.get('isSold') is True:
        return 'contradictory_public_state'
    if code!=requested:
        if status=='active':
            if code in additions:
                return 'alias_to_newly_listed_active'
            return 'alias_to_other_active_in_archive' if code in current else 'alias_to_active_not_in_archive'
        return 'alias_with_public_terminal' if status in ('completed','sold','cancelled') else 'alias_no_terminal_proof'
    return {'active':'same_id_publicly_active','sold':'same_id_publicly_sold',
            'completed':'same_id_publicly_sold','cancelled':'same_id_publicly_cancelled',
            'inactive':'same_id_publicly_inactive','expired':'same_id_publicly_expired',
            'paused':'same_id_publicly_paused'}.get(status,'same_id_unknown_state')


def audit_first_records(records, pairs, day_start):
    """Audit first-seen ledger rows; supports and labels are not computed."""
    by_event={e:Counter() for e in pairs}
    additions={e:p['current']-p['previous'] for e,p in pairs.items()}
    for record in records:
        fields=record.get('after')
        if not isinstance(fields,dict):
            continue
        event=fields.get('event_id')
        if event not in pairs or record.get('newly_observed_id') is not True:
            continue
        clock=poll_clock(record.get('observed_at_utc'))
        if pd.isna(clock) or clock<day_start or clock>pairs[event]['after']+MAX_STALENESS:
            continue
        counts=by_event[event]
        counts['new_code_ledger_rows']+=1
        counts['new_listing_flag_supported_by_schema']+=int('newly_observed_listing' in record)
        counts['new_listing_flag_true']+=int(record.get('newly_observed_listing') is True)
        if record.get('newly_observed_listing') is False:
            continue
        if fields.get('observation_state')!='active' or fields.get('status')!='listing':
            continue
        counts['new_active_code_ledger_rows']+=1
        current=pairs[event]['current']
        first_at=pairs[event]['after'] if record.get('ticket_id') in additions[event] else None
        counts['rows_with_native_first_api_quote']+=int('first_api_quote' in record)
        if first_at is not None:
            _,checked,verified=first_quote(record,event,first_at,current)
            counts['latest_poll_new_code_ledger_rows']+=1
            if verified:
                counts['latest_poll_verified_first_api_quotes']+=1
                terms,price=variant(checked)
                counts['latest_poll_verified_quote_with_all_comparison_terms']+=int(
                    None not in terms and price is not None and np.isfinite(price))
        terms,price=variant(fields)
        for key,value in zip(TERM_FIELDS,terms):
            counts['unsealed_after_has_'+key]+=int(value is not None)
        counts['unsealed_after_has_public_unit_quote']+=int(price is not None and np.isfinite(price))
        counts['unsealed_after_has_all_terms_and_quote']+=int(
            None not in terms and price is not None and np.isfinite(price))
    return {event:dict(c) for event,c in by_event.items()}


def run(commit,clone,utc_day,events, *, now=None, fetch_detail=fetch_public_ticket,
        resolve_event=get_event_id_from_slug,pause=time.sleep):
    if not 1<=len(events)<=MAX_EVENTS or len(set(events))!=len(events) or not all(
            re.fullmatch('[a-z0-9-]{1,128}',e) for e in events):
        raise ValueError('Choose up to three distinct public event slugs')
    start=pd.Timestamp(utc_day,tz='UTC')
    if start.normalize()!=start or start.strftime('%Y-%m-%d')!=utc_day:
        raise ValueError('Specify an ISO UTC date')
    as_jst=lambda t: t.tz_convert('Asia/Tokyo').tz_localize(None)
    now=now or pd.Timestamp.now(tz='UTC')
    entries,read=pinned_endpoint(commit,clone)
    date=start.date()
    obs,=dated_files(entries,OBS,date,date).values()
    changes,=dated_files(entries,CHANGES,date,date).values()
    observations=[row for name in obs for row in decode_records(read(name),name)]
    inventory,conflicts,validation=archive_polls(observations,events,as_jst(now))
    pairs=choose_for_followup(inventory,conflicts,as_jst(now))
    if not pairs:
        raise ValueError('No comparable recent adjacent public inventory polls for the selected events')
    details={}
    # Check old IDs first to minimize age before lookup. No repeated polling.
    stopped=False
    for event,pair in pairs.items():
        a,b=pair['before'],pair['after']
        prior,current=pair['previous'],pair['current']
        report={'previous_jst':local(a).isoformat(),'current_jst':local(b).isoformat(),
                'previous_inventory':len(prior),'current_inventory':len(current),
                'overlap':len(prior&current),'dropped':len(prior-current),
                'new_to_adjacent_poll':len(current-prior),
                'lookups':{kind:{} for kind in ('dropped','retained')},
                'sample_requested':{kind:len(pair[kind]) for kind in ('dropped','retained')}}
        details[event]=report
        try:
            site_event=resolve_event(event) if not stopped else None
        except (URLError,TimeoutError,ValueError) as error:
            report['public_access_error']=type(error).__name__
            stopped=True
            continue
        if not site_event:
            report['lookup_not_performed']='unavailable_event_or_previous_public_access_error'
            continue
        for kind in ('dropped','retained'):
            counts=Counter()
            for code in pair[kind]:
                if stopped:
                    break
                pause(1)
                try:
                    answer=fetch_detail(code)
                except (URLError,TimeoutError,ValueError) as error:
                    counts['public_request_failed']+=1
                    report['public_access_error']=type(error).__name__
                    stopped=True
                    break
                counts[lookup_category(answer,code,site_event,current,current-prior)]+=1
            report['lookups'][kind]=dict(counts)
        report['detail_completed_at_utc']=pd.Timestamp.now(tz='UTC').isoformat()
    records=(row for n,blob in change_log_records(changes,read) for row in decode_records(blob,n))
    first=audit_first_records(records,pairs,as_jst(start))
    return {'status':'development_public_followup_no_training_labels','source_commit':commit,
            'requested_utc_day':utc_day,'began_at_utc':now.isoformat(),
            'source_blob_sha1':{n:entries[n] for n in [*obs,*changes]},
            'poll_audit':validation,'event_followups':details,'first_records_by_event':first,
            'lookup_access_error_stopped_further_requests':stopped,
            'raw_ids_or_text_persisted':False,'used_for_adoption':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--isolated-git',type=Path)
    parser.add_argument('--utc-date',required=True)
    parser.add_argument('--event',action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    outcome=run(args.commit,args.isolated_git,args.utc_date,args.event)
    with args.output.open('x',encoding='utf-8') as stream:
        print(json.dumps(outcome,ensure_ascii=False,indent=2,allow_nan=False),file=stream)
    print(json.dumps(outcome,ensure_ascii=False,indent=2,allow_nan=False))
