"""Replay input sets that do not equate scrape discovery with seller listing age."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import joblib
import numpy as np
import pandas as pd

from bridge_match import attach, checked_bridge
from downstream import ROOT, VALIDATION, fit_one, forecast, free_at, schema, score, time_ready
from observed_burst import audit
from registration import BASELINE, read, read_registration, sha
from runtime_guard import gate, profile_training
from scale_compare import learn_weight, prior_for, validate_clock
from market_scale import apply_mix

DISCOVERY = {'days_since_listing',*(f'market_new_{h}d' for h in (1,3,7))}
FLOW_PREFIXES = ('market_sell_through_', 'market_disappearance_')
EXTRA_FLOW = {*(f'market_{k}_{h}d' for k in ('sold','deleted') for h in (1,3,7))}
RECIPES = ('original', 'no_discovery', 'snapshot_only')


def feature_set(n,c,recipe):
    if recipe not in RECIPES:
        raise ValueError('Unknown inventory treatment')
    n,c=schema(n,c,'core_no_price')
    if recipe!='original':
        n=[f for f in n if f not in DISCOVERY]
    if recipe=='snapshot_only':
        n=[f for f in n if f not in EXTRA_FLOW and not f.startswith(FLOW_PREFIXES)]
    return n,c


def status_by_origin(frame, train):
    basic = gate(frame,profile_training(train),frame.landmark_at.iloc[0])
    per_event = audit(frame)['events']
    uncertain = frame.event_id.map(str).map(lambda k:per_event[k]['risk_unconfirmed_observation_burst'])
    return basic.serve, uncertain.astype(bool), {
        str(k):int(v) for k,v in basic.reasons.loc[~basic.serve].value_counts().items()}


def run(kind, prepared, price, histories, target, output):
    model_dir=ROOT/'decision_support_models'/('demand_state_model' if kind=='demand' else 'alternative_arrival_model')
    sys.path[:0]=[str(model_dir),str(VALIDATION),str(ROOT/'decision_support_models/demand_state_model')]
    from snapshot_inputs import pair_identities
    from train_decision_refresh import archived_arrays, load_pack, matured, old_feature_schema, remove_overlap
    r=read_registration()
    base=ROOT/BASELINE[f'{kind}_comparators']
    f=prepared/f'{kind}_observed.joblib'
    meta=f.with_suffix('.manifest.json')
    if sha(f)!=read(meta)['frame_sha256']:
        raise ValueError('Frozen train data diverged')
    if free_at(output)<(16<<20):
        raise OSError('Insufficient disk space even for compact diagnostics')
    prior=joblib.load(f)
    train_end=pd.Timestamp(prior.attrs['observation_cutoff'])
    packages=[load_pack(p,kind) for p in histories]
    val,valinfo,val_end,vsrc=load_pack(target,kind)
    origin=pd.Timestamp(valinfo['contract']['start_jst'])
    validate_clock(train_end,[(pd.Timestamp(m['contract']['start_jst']),end) for _,m,end,_ in packages],origin)
    train=matured(prior,kind,train_end,train_end)
    predicted=checked_bridge(price)
    def ready(frame):
        # Paired on the previous experiment's exact input applicability.
        return time_ready(attach(frame,predicted),origin+pd.Timedelta(seconds=1))
    seen=ready(val)
    cals=[ready(f) for f,_,_,_ in packages]
    mapping=pair_identities(list(dict.fromkeys(vsrc+[e for _,_,_,src in packages for e in src])))
    train,removed=remove_overlap(ready(train),pd.concat([seen,*cals],ignore_index=True),mapping)
    cals=[remove_overlap(f,seen,mapping)[0] for f in cals]
    n,c=old_feature_schema(joblib.load(base),kind)
    controls=archived_arrays(seen,valinfo,kind)
    train_prior=prior_for(train,kind)
    passes,flag,gate_reasons=status_by_origin(val,train)
    evaluation_flag=flag.loc[seen.index]
    output_metrics={}
    durations={}
    def calculate(p):
        report={'all_paired':score(seen,kind,p)}
        for tag,included in [('burst_observation',evaluation_flag),('other',~evaluation_flag)]:
            report[tag]=score(seen.loc[included],kind,p[included.to_numpy()]) if included.any() else {}
        return report
    for k,v in controls.items():
        output_metrics[k]=calculate(v)
    for recipe in RECIPES:
        a,b=feature_set(n,c,recipe)
        tick=time.perf_counter()
        mdl=fit_one(train,kind,a,b,4)
        durations[recipe]={'fit_seconds':time.perf_counter()-tick,'features':len(a+b)}
        oof=[(f,forecast(mdl,f)) for f in cals]
        w,grid=learn_weight(oof,train_prior,kind)
        tick=time.perf_counter()
        p=forecast(mdl,seen)
        durations[recipe]['warm_seconds']=time.perf_counter()-tick
        output_metrics[recipe]={'before':calculate(p),'after':calculate(apply_mix(p,train_prior,w)),
                               'calibration_weight':w,'development_grid':grid}
        print(kind,recipe,'calibration',w,flush=True)
    files=[f,meta,base,price/'report.json',price/'temporal_forecasts.joblib',Path(__file__)]
    for q in [*histories,target]:
        files.extend([q/'report.json',q/'features.joblib'])
    files.extend(Path(__file__).with_name(k) for k in ('scale_compare.py','runtime_guard.py',
                   'observed_burst.py','downstream.py','bridge_match.py','market_scale.py'))
    receipt={'kind':kind,'pinned_protocol':r['inputs']['protocol_sha256'],
             'training_cutoff_jst':str(train_end),'validation_origin_jst':str(origin),
             'validation_end_jst':str(val_end),'inputs':{str(p):sha(p) for p in files}}
    report={'status':'diagnostic_only','contract':receipt,'train_rows':len(train),'purged':removed,
            'same_scope_rows':len(seen),'raw_rows':len(val),'non_burst_gate_served':int((passes&~flag).sum()),
            'existing_market_gate_served':int(passes.sum()),'burst_rows':int(flag.sum()),
            'gate_reasons':gate_reasons,'decisions_unchanged':True,'timings':durations,'metrics':output_metrics}
    dest=output/hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()[:20]
    payload=json.dumps(report,indent=2,allow_nan=False)
    if free_at(output)<(16<<20):
        raise OSError('Insufficient disk space for compact results')
    output.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(prefix='stable_report_',dir=output) as temp:
        stage=Path(temp)/'result'
        stage.mkdir()
        (stage/'report.json').write_text(payload,encoding='utf-8')
        stage.rename(dest)
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('demand','alternative'),required=True)
    for name in ('prepared','bridge','validation','output'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--calibration',required=True,action='append',type=Path)
    a=p.parse_args()
    print(run(a.kind,a.prepared.resolve(),a.bridge.resolve(),[q.resolve() for q in a.calibration],
              a.validation.resolve(),a.output.resolve()))
