"""Read pinned master CSVs into RAM, without staging a second dataset on disk.

A parity report is input verification, not label or prospective evaluation
evidence. The arrival ledger and scoring remain separate.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from endpoint_labels import load_raw, local
from capture_future_holdout import api_tree_entries, master_blob_names, master_bytes, remote_reader, utc_history_origin
from snapshot_inputs import normalize_frames


def assemble(entries, read):
    names=master_blob_names(entries)
    parts, hashes=[],{}
    history_mark=utc_history_origin(entries,read)
    decoded_bytes=0
    for name in names:
        data=master_bytes(name,entries,read)
        decoded_bytes+=len(data)
        hashes[name]=hashlib.sha256(data).hexdigest()
        parts.append(pd.read_csv(BytesIO(data),dtype=str).fillna('').assign(source_file=name))
    return normalize_frames(parts,names,history_mark),{
        'csv_hashes':hashes,'timezone_proven_from':history_mark,'decoded_master_bytes':decoded_bytes}


def verify_local(frame,receipt,commit,local_path):
    meta=json.loads((local_path/'snapshot_evidence.json').read_text(encoding='utf-8'))
    if (meta.get('commit')!=commit or meta.get('naive_observation_timezone')!='UTC'
            or meta.get('csv_hashes')!=receipt['csv_hashes']
            or meta.get('timezone_proven_from')!=receipt['timezone_proven_from']):
        raise ValueError('Local evidence receipt is not the same pinned master set and clock')
    saved=load_raw(local_path)
    pd.testing.assert_frame_equal(frame,saved,check_exact=True)
    if frame.attrs!=saved.attrs:
        raise ValueError('Local snapshot differs in master metadata')


def run(commit,local_path=None):
    entries=api_tree_entries(commit)
    frame,receipt=assemble(entries,remote_reader(commit,entries))
    if local_path is not None:
        verify_local(frame,receipt,commit,local_path)
    latest=frame.last_observed_at.max()
    if pd.isna(latest):
        raise ValueError('Pinned master frames contain no usable observation clock')
    parity=local_path is not None
    return {**receipt,'commit':commit,
            'status':'development_master_input_parity_only' if parity else 'development_master_read_only',
            **({'rows_equal':len(frame),'fields_equal':len(frame.columns)} if parity else
               {'rows_observed':len(frame),'fields_observed':len(frame.columns)}),
            'latest_observation_jst':local(latest).isoformat(),'all_normalized_values_matched':True if parity else None,
            'new_raw_snapshot_written':False,'prospective_evaluation_performed':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit',required=True)
    scope=parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--compare-local',type=Path)
    scope.add_argument('--development-only',action='store_true',
                       help='Explicitly select an already-designated development snapshot; no parity claim')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report=run(args.commit,args.compare_local)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n')
    print(json.dumps({key:value for key,value in report.items() if key!='csv_hashes'},indent=2))
