"""Read one pinned UTC day to audit evidence readiness; never score or collect site data."""
import argparse
from collections import Counter
from datetime import date
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_thesis_evaluation import ROOT, VALIDATION

sys.path[:0]=[str(VALIDATION.parent),str(ROOT/'hybrid_AI_model19')]
from alternative_endpoints import MAX_LOG_LAG, TERM_FIELDS, first_quote, initial_poll_fields, stamp, variant
from capture_future_holdout import (CHANGES, OBS, api_tree_entries, dated_files, master_blob_names, master_bytes,
                                    remote_reader, utc_history_origin)
from demand_inventory_evidence import complete_polls, poll_clock
from evidence_jsonl import decode_records
from snapshot_inputs import normalize_frames


def same_poll_recovery(earliest, candidate_polls, conflicts, fetch_witnesses):
    possible={}
    count=Counter()
    for key,(written,record) in earliest.items():
        event,code=key
        fields=record['after']
        observed=stamp(fields.get('identity_first_observed_at'))
        if (key in conflicts or pd.isna(observed) or observed!=candidate_polls[event].get(code)
                or not pd.Timedelta(0)<=written-observed<=MAX_LOG_LAG):
            continue
        if 'first_api_quote' not in record:
            possible[key]=(record,observed)
    witnesses,master_pins=fetch_witnesses(possible)
    for key,(record,observed) in possible.items():
        original=record['after']
        if not witnesses.get(key):
            continue
        count['master_has_same_event_and_code']+=1
        enriched=[value for w in witnesses.get(key,()) if (value:=initial_poll_fields(original,w,observed)) is not original]
        if not enriched:
            continue
        details={variant(f) for f in enriched}
        if len(details)!=1:
            count['conflicting_exact_witness_terms']+=1
            continue
        terms,price=details.pop()
        count['verified_same_poll_witness']+=1
        count['performance_verified']+=terms[-1] is not None
        count['valid_price_and_all_terms']+=price is not None and np.isfinite(price) and all(v is not None for v in terms)
    return {'legacy_rows_matching_poll_and_ledger_clock':len(possible),'master_blob_sha1':master_pins,
            **{k:int(count[k]) for k in ('master_has_same_event_and_code','verified_same_poll_witness',
                'conflicting_exact_witness_terms','performance_verified','valid_price_and_all_terms')},
            'date_time_and_value_must_match_independently':True,'synthesized_first_api_quote':False}


def download_witnesses(entries, read, possible):
    if not possible:
        return {},{}
    available=set(master_blob_names(entries))
    expected={r['performer']+'_master.csv' for r,_ in possible.values()}
    if not expected<=available:
        raise ValueError('Missing expected master for a dated initial record')
    epoch=utc_history_origin(entries,read)
    selected={}
    hashes={}
    codes={k[1] for k in possible}
    for filename in sorted(expected):
        master=master_bytes(filename,entries,read)
        for name in (filename,filename+'.gz'):
            if name in entries:
                hashes[name]=entries[name]
        parts=[]
        for frame in pd.read_csv(BytesIO(master),dtype=str,chunksize=20000):
            relevant=frame.loc[frame.ticket_id.isin(codes)].fillna('')
            if not relevant.empty:
                parts.append(relevant)
        if parts:
            parsed=normalize_frames(parts,[filename],epoch)
            for row in parsed.to_dict('records'):
                key=(row['event_id'],row['ticket_id'])
                if key in possible:
                    selected.setdefault(key,[]).append(row)
    return selected,hashes


def review(rows, inventories, fetch_witnesses=None):
    earliest={}
    conflicts=set()
    raw=0
    for record in rows:
        if record.get('newly_observed_id') is not True or record.get('newly_observed_listing') is not True:
            continue
        raw+=1
        event=record['after'].get('event_id')
        code=record.get('ticket_id')
        if not event or not code:
            raise ValueError('A new listing needs both a public event and a code')
        key=(event,code)
        at=stamp(record.get('observed_at_utc'))
        if pd.isna(at):
            raise ValueError('A new listing needs a dated ledger record')
        previous=earliest.get(key)
        if previous is None or previous[0]>at:
            earliest[key]=(at,record)
            conflicts.discard(key)
        elif previous[0]==at and record['after']!=previous[1]['after']:
            conflicts.add(key)
    events={e for e,_ in earliest}
    candidate_polls={e:{} for e in events}
    for event, times in inventories.items():
        if event not in events:
            continue
        for at in sorted(times):
            for code in times[at]:
                if (event,code) in earliest:
                    candidate_polls[event].setdefault(code,at)
    legacy=Counter(); strict=Counter()
    for (event,code),(_,record) in earliest.items():
        has_quote='first_api_quote' in record
        strict['nested_initial_quote']+=has_quote
        if (event,code) in conflicts:
            continue
        original=record['after']
        terms,price=variant(original)
        for k,n in zip(TERM_FIELDS,terms):
            legacy[k]+=n is not None
        public=price is not None and np.isfinite(price)
        legacy['usable_price']+=public
        legacy['all_comparison_fields_and_price']+=public and not any(v is None for v in terms)
        at=candidate_polls[event].get(code)
        strict['seen_in_a_complete_poll_on_this_utc_day']+=at is not None
        _, checked, verified=first_quote(record,event,at,inventories.get(event,{}).get(at,()))
        if verified:
            terms,price=variant(checked)
            public=price is not None and np.isfinite(price)
            strict['verified_nested_quote']+=1
            strict['verified_complete_quote_and_terms']+=public and not any(v is None for v in terms)
    base={'newly_observed_listing_log_rows':raw,'unique_event_code_keys_not_proven_physical_new':len(earliest),
            'event_series':len(events),'conflicting_earliest_code_events':len(conflicts),
            'legacy_after_fields_not_first_quote':{k:int(v) for k,v in legacy.items()},
            **{k:int(strict[k]) for k in ('nested_initial_quote','seen_in_a_complete_poll_on_this_utc_day',
                                     'verified_nested_quote','verified_complete_quote_and_terms')}}
    if fetch_witnesses is not None:
        base['legacy_same_poll_witness_recovery']=same_poll_recovery(earliest,candidate_polls,conflicts,fetch_witnesses)
    return base


def run(commit, day, output, *, recover=False):
    entries=api_tree_entries(commit)
    read=remote_reader(commit,entries)
    group=lambda rx:dated_files(entries,rx,day,day)[day.strftime('%Y%m%d')]
    obs,changes=group(OBS),group(CHANGES)
    record_list=[r for file in obs for r in decode_records(read(file),file)]
    ticks=[poll_clock(row.get('observed_at_utc')) for row in record_list]
    ticks=[t for t in ticks if pd.notna(t)]
    if not ticks:
        raise ValueError('No trusted clock in pinned observations')
    latest=max(ticks)
    inventories,conflicts,audit=complete_polls(record_list,None,latest)
    if not any(inventories.values()):
        raise ValueError('No complete listing inventories in pinned observations')
    result={'schema':'thesis_recent_collection_readiness_v1','git_commit':commit,'utc_day':str(day),
            'git_blob_sha1':{k:entries[k] for k in [*obs,*changes]},'master_files_in_tree':len(master_blob_names(entries)),
            'latest_poll_jst':pd.Timestamp(latest,tz='Asia/Tokyo').isoformat(),
            'events_with_complete_polls':sum(bool(x) for x in inventories.values()),
            'complete_poll_rows':sum(map(len,inventories.values())),
            'conflicting_complete_polls':sum(map(len,conflicts.values())),'poll_exclusions':audit,
            'listing_evidence':review((r for name in changes for r in decode_records(read(name),name)),inventories,
                                      (lambda eligible:download_witnesses(entries,read,eligible)) if recover else None),
            'scope':'UTC daily prefix through pinned collection; not 7-day outcomes and not model evaluation',
            'predictions_fixed':False,'remote_updated':False}
    data=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    with output.open('x',encoding='utf-8') as f:
        f.write(data+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--commit',required=True)
    p.add_argument('--utc-day',required=True,type=date.fromisoformat)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--recover-same-poll',action='store_true',help='Include a read-only audit of corroborating master rows')
    a=p.parse_args()
    print(json.dumps(run(a.commit,a.utc_day,a.output,recover=a.recover_same_poll),indent=2,ensure_ascii=False,allow_nan=False))
