"""Save a compact no-discovery demand candidate, not a deployed model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from downstream import ROOT, VALIDATION, WEIGHT_MIN_BYTES, fit_one, forecast, free_at
from registration import BASELINE, read, read_registration, sha
from runtime_guard import profile_training
from stable_inventory import feature_set


def run(prepared, packs, evidence, output):
    sys.path[:0]=[str(ROOT/'decision_support_models/demand_state_model'),str(VALIDATION)]
    from train_decision_refresh import load_pack, matured, old_feature_schema
    reg=read_registration()
    diagnostic=read(evidence)
    if (diagnostic['status']!='diagnostic_only' or diagnostic['contract']['kind']!='demand'
            or diagnostic['contract']['pinned_protocol']!=reg['inputs']['protocol_sha256']
            or 'no_discovery' not in diagnostic['metrics']):
        raise ValueError('No exact receipt for the feature candidate')
    for f,digest in diagnostic['contract']['inputs'].items():
        if sha(Path(f))!=digest:
            raise ValueError('Reproduce the diagnostic before refitting')
    if free_at(output)<WEIGHT_MIN_BYTES:
        raise OSError('Need free disk reserve before saving weights')
    old=prepared/'demand_observed.joblib'
    meta=old.with_suffix('.manifest.json')
    if sha(old)!=read(meta)['frame_sha256']:
        raise ValueError('Observed archive has changed')
    baseline=ROOT/BASELINE['demand_comparators']
    n,c=old_feature_schema(joblib.load(baseline),'demand')
    n,c=feature_set(n,c,'no_discovery')
    stored=joblib.load(old)
    history=[(stored,pd.Timestamp(stored.attrs['observation_cutoff']))]
    for p in packs:
        f,_,end,_=load_pack(p,'demand')
        history.append((f,end))
    cutoff=max(t for _,t in history)
    if pd.Timestamp(diagnostic['contract']['validation_end_jst']) != cutoff:
        raise ValueError('Final observed cutoff must match selected evidence cohort')
    frame=pd.concat([matured(f,'demand',cutoff,end) for f,end in history],ignore_index=True)
    if frame.duplicated(['landmark_at','ticket_id','event_id']).any():
        raise ValueError('Duplicate training observations')
    paths=[old,meta,baseline,evidence,Path(__file__),
           *(Path(__file__).with_name(s) for s in ('stable_inventory.py','downstream.py','runtime_guard.py')),
           *(p/f for p in packs for f in ('features.joblib','report.json'))]
    guards={str(p):sha(p) for p in paths}
    receipt={'training_cutoff_jst':str(cutoff),'protocol':reg['inputs']['protocol_sha256'],
             'inputs':guards,'fit_rows':len(frame),'recipe':'no_discovery','phase':'development_candidate'}
    dest=output/hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()[:20]
    if dest.exists():
        prior=read(dest/'report.json')
        if prior['contract']!=receipt or prior['weights_sha256']!=sha(dest/'weights.joblib'):
            raise ValueError('Saved candidate does not match its earlier receipt')
        return dest
    learned=fit_one(frame,'demand',n,c,4)
    learned.update(training_support=profile_training(frame),confirmed_through_jst=str(cutoff),
                   calibration='none_for_this_recipe',state='not_promoted')
    if any(sha(Path(p))!=d for p,d in guards.items()):
        raise ValueError('Fit files changed')
    output.mkdir(exist_ok=True,parents=True)
    if free_at(output)<WEIGHT_MIN_BYTES:
        raise OSError('Free disk reserve changed during fit')
    with TemporaryDirectory(prefix='fit19_',dir=output) as scratch:
        stage=Path(scratch)/'result'
        stage.mkdir()
        weights=stage/'weights.joblib'
        joblib.dump(learned,weights,compress=3)
        loaded=joblib.load(weights)
        probe=frame.iloc[-150:]
        np.testing.assert_array_equal(forecast(learned,probe),forecast(loaded,probe))
        summary={'status':'not_promoted','contract':receipt,'weights_sha256':sha(weights),
                 'weights_bytes':weights.stat().st_size,
                 'existing_demand_weights_unchanged':True,'tested_on_future_origin':False}
        (stage/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        stage.rename(dest)
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prepared','diagnostic','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pack',type=Path,required=True,action='append')
    a=p.parse_args()
    print(run(a.prepared.resolve(),[p.resolve() for p in a.pack],a.diagnostic.resolve(),a.output.resolve()))
