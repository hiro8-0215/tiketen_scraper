"""Prove the diskless first-sighting decoder reproduces a verified archive."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

from endpoint_labels import proof
from registration import read, sha
from remote_development_labels import CHANGES, arrivals

from capture_future_holdout import api_tree_entries, dated_files, remote_reader


def reconstruct(meta, entries, read_blob):
    scope=meta['arrival_scope']
    first,last=(date.fromisoformat(scope[key]) for key in ('from_utc_date','through_utc_date'))
    # Strictly parity-only: no discovery outside the previously used window.
    if not 0<=(last-first).days<=7:
        raise ValueError('First-sighting parity requires at most eight dated UTC filesets')
    groups=dated_files(entries,CHANGES,first,last)
    files=[name for group in groups.values() for name in group]
    if len(files)!=scope['raw_blob_count']:
        raise ValueError('Remote file count differs from the pinned saved first-sighting scope')
    h=hashlib.sha256()
    count=0
    for record in arrivals(files,read_blob):
        # Same UTF-8 JSONL record ordering and bytes as collect_arrivals,
        # but do not materialize the output ledger.
        h.update((json.dumps(record,ensure_ascii=False)+'\n').encode('utf-8'))
        count+=1
    digest=h.hexdigest()
    if count!=scope['rows'] or digest!=meta['evidence_hashes']['arrival_evidence.jsonl']:
        raise ValueError('Reconstructed first-sighting ledger differs from the archived record ordering or bytes')
    return {'raw_blob_sha1':{name:entries[name] for name in files},
            'row_count':count,'sha256':digest}


def run(folder):
    manifest,manifest_digest,commit=proof(folder)
    meta=read(manifest)
    path=folder/'arrival_evidence.jsonl'
    if sha(path)!=meta['evidence_hashes'].get(path.name):
        raise ValueError('Local first-sighting ledger differs from its receipt')
    entries=api_tree_entries(commit)
    report=reconstruct(meta,entries,remote_reader(commit,entries))
    if sha(manifest)!=manifest_digest or sha(path)!=report['sha256']:
        raise ValueError('Local archive changed during parity check')
    return {**report,'commit':commit,'manifest_sha256':manifest_digest,
            'status':'prior_development_arrival_bytes_identical',
            'derived_ledger_written':False,'unused_test_consumed':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report=run(args.archive)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_blob_sha1'},indent=2))
