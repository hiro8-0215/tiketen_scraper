"""Verify a historical manual vintage and optionally pin a local future vintage."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import pandas as pd

from registration import JST, ROOT, sha
from price_origin import fresh_active, known_at
from manual_features import join_manual_features
from manual_metadata_audit import tables
from snapshot_inputs import canonical_frame, load_raw

NAMES=('artist','tour','venue')
KEYS=['event_id','ticket_id']
FIELDS=['base_price','capacity','fc_members','total_stages','seat_rule','lottery_date']


def git_vintage(commit,before):
    if not re.fullmatch(r'[a-f0-9]{40}',commit):
        raise ValueError('A full fixed manual commit SHA is required')
    def git(*parts):
        return subprocess.check_output(['git','-C',str(ROOT),*parts])
    at=pd.Timestamp(git('show','-s','--format=%cI',commit).decode().strip()).tz_convert('Asia/Tokyo')
    if at>=before:
        raise ValueError('Manual archive must have been saved before the prediction origin')
    rows={key:git('cat-file','blob',f'{commit}:手動_data/master_{key}.csv') for key in NAMES}
    return at,tables(rows),{k:hashlib.sha256(v).hexdigest() for k,v in rows.items()}


def capture(output):
    source={k:ROOT/'手動_data'/f'master_{k}.csv' for k in NAMES}
    snapshot={k:path.read_bytes() for k,path in source.items()}
    observed_at=datetime.now(JST)
    validated=tables(snapshot)
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in snapshot.items()}
    if any(sha(path)!=hashes[k] for k,path in source.items()):
        raise ValueError('Current manual inputs changed during local capture')
    info={'status':'local_manual_vintage_not_a_forecast','feature_capture_jst':observed_at.isoformat(),
          'file_sha256':hashes,'rows':{k:len(v) for k,v in validated.items()},
          'use_only_at_origins_strictly_after_capture':True,'third_party_timestamp_attested':False}
    with TemporaryDirectory(prefix='m19_manual_',dir=output.parent) as tmp:
        stage=Path(tmp)/'frozen'
        stage.mkdir()
        for name,blob in snapshot.items():
            (stage/f'master_{name}.csv').write_bytes(blob)
        if any(sha(stage/f'master_{k}.csv')!=digest for k,digest in hashes.items()):
            raise ValueError('Local manual vintage failed round-trip bytes check')
        (stage/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        stage.rename(output)
    return info


def audit(source,commit):
    initial=load_raw(source)
    origin=initial.last_observed_at.max()
    if pd.isna(origin):
        raise ValueError('A verified source clock is required')
    clock,manual,hashes=git_vintage(commit,origin.tz_localize('Asia/Tokyo'))
    active=fresh_active(canonical_frame(initial),origin)
    active=active.loc[known_at(active,origin)].copy()
    active['group_slug']=active.source_file.str.removesuffix('_master.csv')
    result=join_manual_features(active,manual)
    if not active[KEYS].reset_index(drop=True).equals(result[KEYS].reset_index(drop=True)):
        raise ValueError('Manual metadata changed the source cohort')
    return {'status':'source_only_metadata_coverage_not_performance','source_jst':origin.tz_localize('Asia/Tokyo').isoformat(),
            'source_evidence_sha256':sha(source/'snapshot_evidence.json'),'manual_commit':commit,
            'manual_jst':clock.isoformat(),'manual_hashes':hashes,'source_rows':len(result),
            'known_source_rows_by_field':{k:int(result[k].notna().sum()) for k in FIELDS},
            'all_fields_known':int(result[FIELDS].notna().all(axis=1).sum()),
            'actual_model_score_computed':False,'training_performed':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--commit',required=True)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--capture-current',type=Path)
    a=p.parse_args()
    if a.output.exists() or (a.capture_current is not None and a.capture_current.exists()):
        raise FileExistsError('Output is already present')
    data=audit(a.source,a.commit)
    if a.capture_current is not None:
        data['new_local_manual_vintage']=capture(a.capture_current)
    with a.output.open('x',encoding='utf-8') as output:
        print(json.dumps(data,indent=2),file=output)
    print(json.dumps(data,indent=2))
