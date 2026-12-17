"""Matched demand comparison with historical, out-of-time reference prices."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bridge_match import checked_bridge
from downstream import HORIZONS, forecast
from market_scale import apply_mix
from registration import read, sha

KEYS=['origin','event_id','ticket_id']
REFERENCES=('past_market','prior_event_median')
BRIDGE_COLUMNS=('bridge_log_reference','bridge_log_ask_ratio')


def verified_forecasts(folder, source_manifest, origin):
    path=folder/'report.json'
    predictions=folder/'temporal_forecasts.joblib'
    guards={str(p):sha(p) for p in (path,predictions)}
    receipt=read(path)
    if (receipt['contract']['inputs'].get(str(source_manifest.resolve()))!=sha(source_manifest)
            or pd.Timestamp(receipt['contract']['cutoff_jst'])!=origin):
        raise ValueError('The bridge archive must pin this same source and exclude later vintages')
    out=checked_bridge(folder)
    if out.origin.gt(origin).any() or not out.origin.eq(origin).any():
        raise ValueError('Bridge coverage clocks must end at the demand forecast origin')
    return out,guards


def join_exact(frame, forecasts):
    """Use only the exact archived public ID; no cross-date identity lookup."""
    identity=pd.MultiIndex.from_arrays([frame.landmark_at,frame.event_id,
                                        frame.get('source_ticket_id',frame.ticket_id)],names=KEYS)
    keys=identity.to_frame(index=False)
    if keys[['origin','event_id']].isna().any().any() or keys.loc[keys.ticket_id.notna()].duplicated().any():
        raise ValueError('Missing origin or duplicate source price bridge key')
    if forecasts[KEYS].isna().any().any() or forecasts.ticket_id.eq('').any():
        raise ValueError('Missing public ID in a saved reference forecast')
    values=forecasts.set_index(KEYS,verify_integrity=True)[list(REFERENCES)].reindex(identity)
    known=(np.isfinite(values)&values.gt(0)).all(axis=1).to_numpy()
    ask=pd.to_numeric(frame.price,errors='raise').to_numpy(float)
    known&=np.isfinite(ask)&(ask>0)
    return frame.assign(**{k:values[k].to_numpy(float) for k in REFERENCES}),pd.Series(known,index=frame.index)


def recover_codes(frame, snapshot):
    """Invert the old normalization within one snapshot; no inferred alias across dates."""
    active=snapshot.loc[snapshot.status.eq('listing')&snapshot.observation_state.eq('active')].copy()
    event=active.event_id.astype(str)
    created=active.created_at_unix.astype(str).str.removesuffix('.0')
    codes=active.ticket_id.astype(str)
    direct=active.assign(_logical=event+'|ticket:'+codes)
    from_creation=active.loc[created.str.fullmatch(r'[0-9]+')].assign(_logical=event+'|created:'+created)
    choices=pd.concat([direct,from_creation],ignore_index=True)
    proof=['event_id','_logical','raw_description','price','quantity']
    left=frame.rename(columns={'ticket_id':'_logical'}).copy()
    for col in ('price','quantity'):
        for table in (left,choices):
            table[col]=pd.to_numeric(table[col],errors='coerce')
    choices=choices.loc[np.isfinite(choices.price)&choices.price.gt(0)&choices.quantity.gt(0)]
    choices=choices[proof+['ticket_id']].drop_duplicates()
    # Duplicate evidence is ambiguous even when it came from the same second.
    choices=choices.loc[~choices.duplicated(proof,keep=False)]
    matched=left[proof].merge(choices,on=proof,how='left',validate='many_to_one',sort=False)
    result=pd.Series(matched.ticket_id.to_numpy(),index=frame.index)
    return result.mask(result.notna()&pd.DataFrame({'event':frame.event_id,'id':result}).duplicated(keep=False))


def recover_history(frame, price_folder, forecast_clocks):
    from snapshot_inputs import load_raw
    if 'source_ticket_id' in frame:
        return frame,{}
    contract=read(price_folder/'report.json')['contract']
    needed=set(pd.DatetimeIndex(frame.landmark_at))&set(pd.DatetimeIndex(forecast_clocks))
    ids=pd.Series(None,index=frame.index,dtype=object)
    restored=set()
    folders=sorted({Path(path).parent for path in contract['inputs'] if Path(path).name=='normalized_snapshot.json'})
    for folder in folders:
        # The original physical cohort no longer contains public codes. The
        # frozen archive pins both CSVs and the normalization used at that time.
        pins={p:d for p,d in contract['inputs'].items() if Path(p).parent==folder}
        if (str(folder/'identity_links.csv') not in pins
                or set(folder.glob('*_master.csv'))!={Path(p) for p in pins if p.endswith('_master.csv')}
                or any(sha(Path(p))!=d for p,d in pins.items())):
            raise ValueError(f'Original training archive changed: {folder.name}')
        raw=load_raw(folder)
        at=raw.last_observed_at.max()
        if at not in needed:
            continue
        if at in restored:
            raise ValueError('Multiple training archives at the same bridge time')
        restored.add(at)
        sel=frame.landmark_at.eq(at)
        ids.loc[sel]=recover_codes(frame.loc[sel],raw)
    if restored!=needed:
        raise ValueError('Failed to recover an original archive for each cross-fitted training clock')
    return frame.assign(source_ticket_id=ids),{'saved_training_codes_recovered':int(ids.notna().sum()),
        'exact_source_clock_count':len(restored),'other_or_ambiguous_codes_kept_missing':int(ids.isna().sum())}


def with_columns(frame, reference):
    price=frame['price'].to_numpy(float)
    ref=frame[reference].to_numpy(float)
    if not np.isfinite([price,ref]).all() or (price<=0).any() or (ref<=0).any():
        raise ValueError('No missing or invalid comparison prices on scored rows')
    return frame.assign(bridge_log_reference=np.log(ref),bridge_log_ask_ratio=np.log(price)-np.log(ref))


def predict_all(fit, source, served):
    p=np.full((len(source),len(HORIZONS),3),np.nan)
    if served.any():
        p[served]=apply_mix(forecast(fit,source.loc[served]),fit['prior'],fit['prior_weight'])
    q=p[served]
    if (not np.isfinite(q).all() or not np.allclose(q.sum(axis=2),1.,rtol=0,atol=1e-8)
            or (q<0).any() or (np.diff(q[:,:,1:],axis=1)<-1e-9).any()):
        raise ValueError('The price bridge broke the demand probability paths')
    return p


def experiment(pack, train, calibration, source, base_served, bridge, train_model, n, c, prior, profile, recipe):
    training,ok_train=join_exact(train,bridge)
    validation,ok_cal=join_exact(calibration,bridge)
    start,ok_start=join_exact(source,bridge)
    if min(ok_train.sum(),ok_cal.sum())<100 or not base_served.index.equals(start.index):
        raise ValueError(f'Not enough matched prices: train={ok_train.sum()}, calibration={ok_cal.sum()}')
    train_matched,cal_matched=training.loc[ok_train],validation.loc[ok_cal]
    served=ok_start&base_served
    predictions,timing={},{}
    for method,ref in (('no_reference',None),('median_reference','prior_event_median'),('learned_reference','past_market')):
        date=time.perf_counter()
        num=list(n)+list(BRIDGE_COLUMNS) if ref else n
        a,b=(with_columns(f,ref) for f in (train_matched,cal_matched)) if ref else (train_matched,cal_matched)
        fitted=train_model(pack,num,c,a,b,recipe,profile,prior)
        view=start.copy()
        if ref:
            matched=with_columns(start.loc[served],ref)
            for col in BRIDGE_COLUMNS:
                view[col]=matched[col].reindex(start.index)
        predictions[method]=predict_all(fitted,view,served)
        timing[method]={'fit_cal_predict_seconds':time.perf_counter()-date,'prior_weight':fitted['prior_weight']}
    return predictions,served,{'training_pairs':int(ok_train.sum()),'train_rows':len(train),
                              'calibration_pairs':int(ok_cal.sum()),'calibration_rows':len(calibration),
                              'forecast_pairs_before_demand_gate':int(ok_start.sum()),
                              'served_after_demand_gate':int(served.sum()),'timing':timing,
                              'no_ask_used_for_the_reference_itself':True}
