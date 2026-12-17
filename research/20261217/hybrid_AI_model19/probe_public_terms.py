"""Bounded live Model19 field-availability probe; never save raw offers or labels."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode
from urllib.error import URLError

import numpy as np

from alternative_endpoints import TERM_FIELDS, qualified, variant
from registration import ROOT

sys.path.insert(0,str(ROOT))
from collection_evidence import fetch_public_ticket
from scraper import capture_initial_api_terms, fetch_html, get_event_id_from_slug

MAX_EVENTS, MAX_PER_EVENT, MAX_DETAILS_PER_EVENT = 3, 24, 4
API='https://ticketen.jp/api/tickets/all?'
SITE_FIELDS=('eventDate','eventStartTime','venue','dateId','deliveryMethod','seatType','description')


def description_size(fields):
    text=fields.get('raw_description')
    return len(text) if isinstance(text,str) else 0


def report_rows(rows, slug, event, when):
    raw, converted = Counter(), Counter()
    descriptions=[]
    date_keys={}
    for row in rows:
        raw.update(key for key in SITE_FIELDS if row.get(key) not in ('',None,{}))
        fields=capture_initial_api_terms(row,slug,event,when)['after']
        terms,quote=variant(fields)
        converted.update(key for key,value in zip(TERM_FIELDS,terms) if value is not None)
        if quote is not None and np.isfinite(quote):
            converted['public_unit_quote']+=1
            if all(value is not None for value in terms):
                converted['all_terms_and_public_quote']+=1
        descriptions.append(description_size(fields))
        if isinstance(row.get('dateId'),str) and row['dateId'] and terms[-1] is not None:
            date_keys.setdefault(row['dateId'],set()).add(terms[-1])
    return {'active_sample_rows':len(rows),'raw_nonblank':{key:raw[key] for key in SITE_FIELDS},
            'usable_after_local_serialization':{key:converted[key] for key in (
                *TERM_FIELDS,'public_unit_quote','all_terms_and_public_quote')},
            'distinct_public_date_ids':len(date_keys),
            'date_ids_with_inconsistent_schedule_within_sample':sum(len(values)>1 for values in date_keys.values()),
            'max_description_characters':max(descriptions,default=0)}


def confirmed_active(rows,event,limit):
    if not isinstance(rows,list) or len(rows)>limit:
        raise ValueError('Public response ignored the bounded sample request')
    active=[]
    seen=set()
    for row in rows:
        if not isinstance(row,dict) or row.get('status')!='active':
            continue
        code=row.get('shareCode')
        if row.get('eventId')!=event or not isinstance(code,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',code):
            raise ValueError('Active row has a missing or different public identity')
        if code not in seen:
            active.append(row)
            seen.add(code)
    return active


def enrichability(sample,slug,event,when,detail):
    """Compare only the same active listing, without ascribing later terms to its first poll."""
    code=sample['shareCode']
    other=detail(code)
    if (not other or other.get('status')!='active' or other.get('eventId')!=event
            or other.get('shareCode')!=code):
        return {'status':'not_verified_same_active_listing'}
    a,b=(capture_initial_api_terms(row,slug,event,when)['after'] for row in (sample,other))
    (first_terms,first_quote),(later_terms,later_quote)=(variant(value) for value in (a,b))
    gained=[k for k,x,y in zip(TERM_FIELDS,first_terms,later_terms) if x is None and y is not None]
    changed=[k for k,x,y in zip(TERM_FIELDS,first_terms,later_terms) if x is not None and x!=y]
    first_all=first_quote is not None and np.isfinite(first_quote) and None not in first_terms
    later_all=later_quote is not None and np.isfinite(later_quote) and None not in later_terms
    price_matches=first_quote is not None and np.isfinite(first_quote) and first_quote==later_quote
    return {'status':'separate_live_detail_read','gained_comparison_fields':gained,
            'changed_or_missing_comparison_fields':changed,
            'public_quote_matches':bool(price_matches),
            'list_has_all_conditions':bool(first_all),'detail_has_all_conditions':bool(later_all),
            'detail_filled_all_without_observed_conflict':bool(
                not first_all and later_all and price_matches and not changed),
            'list_description_chars':description_size(a),
            'detail_description_chars':description_size(b)}


def sample_points(size, count):
    count=min(size,count)
    return [] if not count else [0] if count==1 else [i*(size-1)//(count-1) for i in range(count)]


def detail_totals(details):
    matched=[r for r in details if r['status']=='separate_live_detail_read']
    return {'queried':len(details),'same_active_listing':len(matched),
            'any_comparison_condition_gained':sum(bool(r['gained_comparison_fields']) for r in matched),
            'any_comparison_condition_changed_or_lost':sum(bool(r['changed_or_missing_comparison_fields']) for r in matched),
            'matched_public_quote':sum(r['public_quote_matches'] for r in matched),
            'now_full_with_no_observed_conflict':sum(r['detail_filled_all_without_observed_conflict'] for r in matched),
            'gained_by_field':dict(Counter(k for r in matched for k in r['gained_comparison_fields'])),
            'full_terms_detail_only':sum(r['detail_has_all_conditions'] for r in matched)}


def run(slugs, limit, *, details_per_event=0, pause=time.sleep):
    if (not 1<=len(slugs)<=MAX_EVENTS or len(set(slugs))!=len(slugs)
            or not all(re.fullmatch(r'[a-z0-9-]{1,128}',s) for s in slugs)
            or not 1<=limit<=MAX_PER_EVENT or not 0<=details_per_event<=MAX_DETAILS_PER_EVENT):
        raise ValueError('Supply 1–3 distinct public event slugs, 1–24 offers and 0–4 detail reads per event')
    reports={}
    for slug in slugs:
        event=get_event_id_from_slug(slug)
        if event is None:
            raise ValueError('Could not resolve the requested public event')
        url=API+urlencode({'context':'event','eventId':event,'activeOnly':1,'limit':limit,'offset':0})
        payload=json.loads(fetch_html(url))
        when=datetime.now(timezone.utc).isoformat()
        sample=confirmed_active(payload.get('tickets'),event,limit)
        page_report=report_rows(sample,slug,event,when)
        details=[]
        for index in sample_points(len(sample),details_per_event):
            pause(1)
            try:
                detail=enrichability(sample[index],slug,event,when,fetch_public_ticket)
            except (URLError,TimeoutError,ValueError) as error:
                detail={'status':'detail_not_available','error_type':type(error).__name__}
            details.append(detail)
        reports[slug]={'read_at_utc':when,'detail_probes':details,
                       'detail_totals':detail_totals(details),**page_report}
        pause(1)
    return {'status':'public_active_list_sample_only','events':reports,'requested_per_event':limit,
            'details_requested_per_event':details_per_event,'not_new_listing_proof':True,
            'not_complete_poll':True,'development_only_no_label':True,
            'raw_tickets_persisted':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--event',required=True,action='append')
    parser.add_argument('--per-event',default=12,type=int)
    detail=parser.add_mutually_exclusive_group()
    detail.add_argument('--sample-detail',action='store_true',help='Inspect one detail per event')
    detail.add_argument('--details-per-event',type=int,default=0)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result=run(args.event,args.per_event,details_per_event=1 if args.sample_detail else args.details_per_event)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))
