"""Development-only, bounded Model19 endpoint reconstruction without staging CSVs.

All remote files belong to one commit. No forecast, row-level result, purchase
claim or prospective candidate receipt is created.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd

from alternative_endpoints import alternatives, from_verified_inputs
from endpoint_labels import WINDOWS, coverage_records, load_raw, local, outcome_tables, proof
from registration import read, sha
from remote_snapshot_frame import assemble

from capture_future_holdout import CHANGES, OBS, api_tree_entries, dated_files, remote_reader, tree_entries
from evidence_jsonl import arrival_record, decode_records
from import_evidence import change_log_records

GAP=pd.Timedelta(hours=2)


def window(initial,future):
    start,end=(f.last_observed_at.max() for f in (initial,future))
    if (pd.isna(start) or pd.isna(end)
            or not start+pd.Timedelta(days=max(WINDOWS))<=end<=start+pd.Timedelta(days=max(WINDOWS))+GAP):
        raise ValueError('Expect a mature seven-day endpoint, collected within two hours after the deadline')
    return start,end


def names_for(entries, pattern, first, last):
    utc_day=lambda at:local(at).tz_convert('UTC').date()
    groups=dated_files(entries,pattern,utc_day(first),utc_day(last))
    return [name for group in groups.values() for name in group]


def observation_records(names,read_blob):
    return [record for name in names for record in decode_records(read_blob(name),name)]


def arrivals(names,read_blob):
    count=0
    for name,blob in change_log_records(names,read_blob):
        for record in decode_records(blob,name):
            if (value:=arrival_record(record)) is not None:
                count+=1
                yield value
    if not count:
        raise ValueError('Empty first-sighting ledger cannot prove the arrival scope')


def archived_evidence(target,metadata,entries,read_blob):
    """Re-fetch the exact observation set; reuse the existing verified packed ledger."""
    expected=metadata['evidence_hashes']
    observations=sorted(name for name in expected if OBS.fullmatch(name))
    name='arrival_evidence.jsonl'
    path=target/name
    if name not in expected:
        raise ValueError('Missing saved arrival evidence')
    ledger=path.read_bytes()
    if hashlib.sha256(ledger).hexdigest()!=expected[name]:
        raise ValueError('Missing or changed saved arrival evidence')
    def verify(name):
        blob=read_blob(name)
        if hashlib.sha256(blob).hexdigest()!=expected[name]:
            raise ValueError('Observation bytes differ from the same archive receipt')
        return blob
    return observation_records(observations,verify),decode_records(ledger,name),observations


def label_counts(frame):
    return {str(h):dict(Counter(str(x) for x in frame.loc[frame.horizon_days.eq(h),'outcome']))
            for h in WINDOWS}


def pinned_endpoint(commit,isolated_git=None):
    entries=api_tree_entries(commit) if isolated_git is None else tree_entries(isolated_git,commit)
    # Identical blob validation whether the pinned tree came from REST or Git.
    return entries,remote_reader(commit,entries)


def run(source,commit,target=None,*,isolated_git=None):
    origin_manifest,origin_digest,origin_commit=proof(source)
    if commit==origin_commit:
        raise ValueError('Origin and endpoint must be different saved observations')
    initial=load_raw(source)
    origin_clock=initial.last_observed_at.max()
    cutoff=origin_clock+pd.Timedelta(days=max(WINDOWS))
    if pd.isna(cutoff) or local(cutoff)>pd.Timestamp.now(tz='Asia/Tokyo'):
        raise ValueError('Seven days have not elapsed since the verified source clock')
    entries,read_blob=pinned_endpoint(commit,isolated_git)
    future,remote=assemble(entries,read_blob)
    start,end=window(initial,future)
    if target is not None:
        target_manifest,target_digest,target_commit=proof(target)
        meta=read(target_manifest)
        if (target_commit!=commit or meta['csv_hashes']!=remote['csv_hashes']
                or meta['timezone_proven_from']!=remote['timezone_proven_from']):
            raise ValueError('The archive does not certify exactly this pinned endpoint')
        records,changes,observations=archived_evidence(target,meta,entries,read_blob)
        change_blobs=None
    else:
        observations=names_for(entries,OBS,start-GAP,end)
        change_blobs=names_for(entries,CHANGES,start,end)
        utc_day=lambda at:local(at).tz_convert('UTC').date().isoformat()
        # The logical receipt exists only in memory. Iterating the full
        # pinned change scope, including prefix checks, must succeed.
        meta={'arrival_scope':{'from_utc_date':utc_day(start),'through_utc_date':utc_day(end)},
              'evidence_hashes':{'arrival_evidence.jsonl':'derived_in_memory_from_pinned_blobs'}}
        records=observation_records(observations,read_blob)
        changes=arrivals(change_blobs,read_blob)
    price,demand,_=outcome_tables(initial,future,records,start,end,1)
    alternative,alt_audit=alternatives(initial,future,records,changes,start,end,1,meta)
    compared={}
    if target is not None:
        expected=load_raw(target)
        expected_records=coverage_records([target])
        baseline_price,baseline_demand,_=outcome_tables(initial,expected,expected_records,start,end,1)
        baseline_alt,_=from_verified_inputs(initial,expected,expected_records,target,meta,start,end,1)
        keys=['slot','event_id','ticket_id']
        for name,a,b in (('price',price,baseline_price),('demand',demand,baseline_demand),
                         ('alternative',alternative,baseline_alt)):
            order=keys+(['horizon_days'] if 'horizon_days' in a else [])
            pd.testing.assert_frame_equal(a.sort_values(order).reset_index(drop=True),
                                          b.sort_values(order).reset_index(drop=True),
                                          check_exact=True)
            compared[name]=len(a)
        if sha(target_manifest)!=target_digest:
            raise ValueError('Archive receipt changed during comparison')
    if sha(origin_manifest)!=origin_digest:
        raise ValueError('Origin receipt changed during reconstruction')
    return {'status':'development_only_no_forecast_or_adoption',
            'origin_commit':origin_commit,'origin_receipt_sha256':origin_digest,'endpoint_commit':commit,
            'observed_origin_jst':local(start).isoformat(),'verified_through_jst':local(end).isoformat(),
            'endpoint_master_sha256':remote['csv_hashes'],
            'raw_derived_change_blob_sha1':({n:entries[n] for n in change_blobs} if change_blobs is not None else None),
            'endpoint_observation_blob_sha1':{n:entries[n] for n in observations},
            'archived_arrival_file_sha256':(meta['evidence_hashes']['arrival_evidence.jsonl'] if target else None),
            'verified_equal_archive_rows':compared,'development_confirmed_prices':int(price.outcome.notna().sum()),
            'demand_outcomes':label_counts(demand),'alternative_outcomes':label_counts(alternative),
            'alternative_audit':alt_audit,'raw_snapshot_written':False,
            'training_performed':False,'unused_test_consumed':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--endpoint-commit',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--isolated-git',type=Path,
                        help='Use a separate collection-repo clone which already has the exact commit tree')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--compare-archive',type=Path,help='Use and confirm the same saved development pair')
    mode.add_argument('--designated-development-only',action='store_true',
                      help='Read the pinned raw change ledger; never use for final origins')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report=run(args.source,args.endpoint_commit,args.compare_archive,isolated_git=args.isolated_git)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n')
    print(json.dumps({key:report[key] for key in ('status','verified_equal_archive_rows',
                     'development_confirmed_prices','demand_outcomes','alternative_outcomes')},indent=2))
