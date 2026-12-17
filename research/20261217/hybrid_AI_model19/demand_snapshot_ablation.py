"""Refit candidate recipes on development archives; do not score or select prospectively."""
import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd

from downstream import ROOT,VALIDATION,fit_one,forecast,score
from market_scale import apply_mix
from observed_burst import audit
from registration import BASELINE,read,read_registration,sha
from scale_compare import learn_weight,prior_for
from stable_inventory import feature_set

CURRENT_MARKET={'market_active_count','market_price_min','market_price_median','market_price_q25',
                'market_price_q75','price_to_market_median','market_cheaper_active_count'}


def current_only(numeric,categorical):
    n,c=feature_set(numeric,categorical,'snapshot_only')
    def allowed(v):
        return v in CURRENT_MARKET or not v.startswith(('market_','price_to_market_','price_to_prior_'))
    return [v for v in n if allowed(v)],[v for v in c if allowed(v)]


def chronological(train_end, cal_start, cal_end, dev_start, dev_end):
    if not train_end<cal_start<cal_end<dev_start<dev_end:
        raise ValueError('Train, calibration and development-check roles must be disjoint')
    if min(cal_end-cal_start,dev_end-dev_start)<pd.Timedelta(days=7):
        raise ValueError('Development cohorts need full seven-day follow-up')


def load_development(prepared, calibration, development):
    sys.path[:0]=[str(ROOT/'decision_support_models/demand_state_model'),str(VALIDATION)]
    from train_decision_refresh import load_pack,matured,remove_overlap
    from snapshot_inputs import pair_identities
    pins=read_registration()['inputs']
    base=ROOT/BASELINE['demand_comparators']
    old=prepared/'demand_observed.joblib'
    oldmeta=old.with_suffix('.manifest.json')
    if sha(old)!=read(oldmeta)['frame_sha256']:
        raise ValueError('Observed training archive changed')
    guards={str(p):sha(p) for p in (base,old,oldmeta,*[d/name for d in (calibration,development)
                                        for name in ('features.joblib','report.json')])}
    history=joblib.load(old)
    train_end=pd.Timestamp(history.attrs['observation_cutoff'])
    cal,meta_c,end_c,csrc=load_pack(calibration,'demand')
    dev,meta_d,end_d,dsrc=load_pack(development,'demand')
    start_c,start_d=(pd.Timestamp(m['contract']['start_jst']) for m in (meta_c,meta_d))
    chronological(train_end,start_c,end_c,start_d,end_d)
    groups=audit(dev)['events']
    mapping=pair_identities(list(dict.fromkeys([*csrc,*dsrc])))
    train=matured(history,'demand',train_end,train_end)
    train,dropped=remove_overlap(train,pd.concat([cal,dev],ignore_index=True),mapping)
    cal,cal_drop=remove_overlap(cal,dev,mapping)
    train=train.loc[train.price.gt(0)].copy()
    cal=cal.loc[cal.price.gt(0)].copy()
    return dict(train=train,cal=cal,dev=dev,dev_meta=meta_d,base=base,guards=guards,mapping=mapping,
                cutoff=train_end,cal_start=start_c,cal_end=end_c,dev_start=start_d,dev_end=end_d,
                train_purged=dropped,cal_purged=cal_drop,protocol=pins['protocol_sha256'],groups=groups)


def replay(prepared, calibration, development, output):
    if output.exists():
        raise FileExistsError(output)
    pack=load_development(prepared,calibration,development)
    from train_decision_refresh import archived_arrays,old_feature_schema
    train,cal,dev,meta_d,base,guards,groups=(pack[k] for k in
        ('train','cal','dev','dev_meta','base','guards','groups'))
    seen=dev.loc[dev.price.gt(0)].copy()
    incumbent=archived_arrays(seen,meta_d,'demand')['archived_multiclass']
    burst=seen.event_id.astype(str).map(lambda e:groups[e]['risk_unconfirmed_observation_burst']).to_numpy()
    def metrics(values):
        return {tag:score(seen.loc[mask],'demand',values[mask]) for tag,mask in
                [('all',np.ones(len(seen),dtype=bool)),('burst',burst),('other',~burst)] if mask.any()}
    baseline_scores=metrics(incumbent)
    n,c=old_feature_schema(joblib.load(base),'demand')
    fixed=prior_for(train,'demand')
    results={}
    for label, (numeric,categorical) in {
            'no_discovery':feature_set(n,c,'no_discovery'),
            'snapshot_with_prior_sales':feature_set(n,c,'snapshot_only'),
            'current_snapshot_no_sales_history':current_only(n,c),
        }.items():
        print(f'Development fit {label}: {len(train):,} source rows',flush=True)
        at=time.perf_counter()
        model=fit_one(train,'demand',numeric,categorical,4)
        raw_c=forecast(model,cal)
        weight,grid=learn_weight([(cal,raw_c)],fixed,'demand')
        raw_dev=forecast(model,seen)
        results[label]={'columns':numeric+categorical,'seconds_fit_cal_score':time.perf_counter()-at,
                        'calibration_weight':weight,'calibration_grid':grid,'raw':metrics(raw_dev),
                        'calibrated':metrics(apply_mix(raw_dev,fixed,weight))}
    if any(sha(Path(p))!=h for p,h in guards.items()):
        raise ValueError('Development inputs changed during the run')
    result={'status':'existing_archive_only_not_prospective','protocol_sha256':pack['protocol'],
            'training_cutoff_jst':str(pack['cutoff']),
            'calibration_window_jst':[str(pack[k]) for k in ('cal_start','cal_end')],
            'development_window_jst':[str(pack[k]) for k in ('dev_start','dev_end')],'input_sha256':guards,
            'training_rows':len(train),'train_overlap_rows_removed':pack['train_purged'],
            'calibration_rows':len(cal),'calibration_overlap_rows_removed':pack['cal_purged'],
            'natural_development_rows':len(dev),'compared_development_rows':len(seen),
            'compared_burst_rows':int(burst.sum()),'archived_multiclass':baseline_scores,
            'results':results,'candidate_weights_saved':False,'adoption_verified':False,
            'evaluation_data_previously_used_for_development':True}
    with output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('prepared','calibration','development','output'):
        p.add_argument('--'+x,type=Path,required=True)
    a=p.parse_args()
    result=replay(*(getattr(a,x).resolve() for x in ('prepared','calibration','development','output')))
    for name,scores in [('archived_multiclass',result['archived_multiclass']),*[
            (k,v['calibrated']) for k,v in result['results'].items()]]:
        print(name,{c:[round(x['log_loss'],4) if 'log_loss' in x else None for x in v.values()]
                    for c,v in scores.items()})
