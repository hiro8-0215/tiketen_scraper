"""Audit saved demand cohorts against dated active polls, without fitting.

Reads only prepared local inputs. Never rewrites the saved labels or models.
"""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from demand_observations import ActiveObservationIndex, LABEL_VERSION, label_with_active_evidence
from observation import coverage_records, read_snapshot
from snapshot_inputs import identity_map
from stage_cache import file_hash
from progress import atomic_json


def audit(prepared, output, compare_prepared=None):
    prepared = Path(prepared)
    path = prepared/'demand_observed.joblib'
    meta = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    digest = file_hash(path)
    if digest != meta['frame_sha256']:
        raise ValueError('Saved training frame changed')
    frame = joblib.load(path)
    cutoff = pd.Timestamp(frame.attrs['observation_cutoff'])
    link_paths = sorted((prepared/'inputs').glob('*/identity_links.csv'))
    if not link_paths:
        raise ValueError('No saved identity evidence')
    evidence_paths = (link_paths + sorted((prepared/'inputs/target').glob('observation_*.jsonl'))
                      + sorted((prepared/'inputs/target').glob('*_master.csv')))
    guards = {}
    for evidence in evidence_paths:
        expected = meta['input_hashes'].get(str(evidence.resolve()))
        actual = file_hash(evidence)
        if expected is None or expected != actual:
            raise ValueError('Frozen evidence missing/changed: '+str(evidence))
        guards[str(evidence.resolve())] = actual
    link_frames = [pd.read_csv(p, dtype=str).fillna('') for p in link_paths]
    identities = identity_map(link_frames)
    records = coverage_records([prepared/'inputs/target'])
    later = read_snapshot(prepared/'inputs/target',identities).set_index('logical_id')
    print(f'Loaded {len(frame):,} saved feature rows, {len(records):,} polls',flush=True)
    index = ActiveObservationIndex(records, identities, cutoff=cutoff, wanted=set(frame.ticket_id))
    report = {'label_version':LABEL_VERSION, 'training_executed':False,
              'saved_inputs_updated':False, 'prepared':str(prepared.resolve()),
              'cutoff':str(cutoff), 'input_frame_sha256':digest,
              'evidence_hashes':guards,
              'active_evidence_audit':index.audit, 'horizons':{},
              'limitations':['Recovery is conditional on a dated active poll within 2h after the endpoint.',
                             'Missing observations remain unknown; no absence-to-negative inference.',
                             'This audit does not train or estimate improved model accuracy.']}
    old = None
    if compare_prepared:
        old_path = Path(compare_prepared)/'demand_observed.joblib'
        old_meta = json.loads(old_path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
        if file_hash(old_path) != old_meta['frame_sha256']:
            raise ValueError('Comparison training frame changed')
        old = joblib.load(old_path).set_index(['ticket_id','landmark_at'])
    for h in [1,3,5,7]:
        target = f'state_{h}d'
        counts = frame[target].value_counts()
        candidates = frame[frame[target].eq(-1)
                           & (frame.landmark_at+pd.Timedelta(days=h)).le(cutoff)
                           & (frame.performance_at.isna()
                              | frame.performance_at.gt(frame.landmark_at+pd.Timedelta(days=h)))]
        recovered = candidates.apply(lambda r: label_with_active_evidence(
            r, later.loc[r.ticket_id] if r.ticket_id in later.index else None,
            r.landmark_at,h,index,r.ticket_id)==0,axis=1)
        recovered_keys = set(zip(candidates.loc[recovered,'ticket_id'],candidates.loc[recovered,'landmark_at']))
        item = {'original_counts':{str(k):int(v) for k,v in counts.items()},
                'dated_active_recoverable':int(recovered.sum()),
                'by_source':{str(t):int(n) for t,n in candidates.loc[recovered].groupby('landmark_at').size().items()}}
        if old is not None:
            paired = frame.set_index(['ticket_id','landmark_at'])[[target]].join(old[[target]],rsuffix='_old',how='inner')
            lost = paired[paired[target+'_old'].eq(0)&paired[target].eq(-1)]
            item.update(previously_active_now_unknown=len(lost),
                        lost_with_dated_recovery=sum(key in recovered_keys for key in lost.index))
        report['horizons'][str(h)] = item
        print(h,item,flush=True)
    if file_hash(path) != digest:
        raise ValueError('Training input changed during audit')
    if any(file_hash(Path(name)) != digest for name,digest in guards.items()):
        raise ValueError('Frozen evidence changed during audit')
    atomic_json(Path(output),report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--compare-prepared',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    audit(args.prepared,args.output,args.compare_prepared)
