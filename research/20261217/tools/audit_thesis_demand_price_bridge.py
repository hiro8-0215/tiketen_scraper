"""Matched historical demand fit: ask only, observed market median, or Model16 bridge."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from audit_thesis_evaluation import ROOT, VALIDATION, DAYS, read, sha
from audit_thesis_november import hashes

PACKS=('a309cb4a42442a813a31','f2e7bfdb779a26504dbc','31df24d062cf125366ba')
ARMS=('ask_only','market_median','model16_bridge')
NUMERIC=('price','quantity','days_since_listing','days_until_event','seller_rating',
         'market_active_count','market_prior_sold_count',*(f'market_{state}_{d}d' for state in ('new','sold','deleted') for d in (1,3,7)),
         'semantic_is_fc_early','semantic_is_random')
CATEGORICAL=('event_id','group_slug','venue','ticket_type','name_type','delivery_method','perf_day_of_week',
             'perf_month','perf_hour','semantic_seat_level','semantic_row_position','semantic_winning_route',
             'semantic_name_status','semantic_identity_check','semantic_distribution_type','semantic_visibility')
REFERENCE=('log_comparison_price','log_ask_to_comparison_price')


def arm_frame(frame, arm):
    cols=list(NUMERIC+CATEGORICAL)
    f=frame.loc[:,cols].copy()
    if arm not in ARMS:
        raise ValueError('Unknown price ablation arm')
    if arm!='ask_only':
        p=frame['market_price_median' if arm=='market_median' else 'fair_price'].to_numpy(float)
        a=f.price.to_numpy(float)
        if not np.isfinite([a,p]).all() or np.any(a<=0) or np.any(p<=0):
            raise ValueError('All matched input prices must be positive and finite')
        f[REFERENCE[0]],f[REFERENCE[1]]=np.log(p),np.log(a)-np.log(p)
    return f


def score(valid, probs):
    result={}
    for j,h in enumerate(DAYS):
        y=valid[f'state_{h}d'].to_numpy(int)
        idx=y>=0
        if set(y[idx])!={0,1,2} or not np.isin(y,[-1,0,1,2]).all():
            raise ValueError('Scored results need all three confirmed states')
        part={'confirmed':int(idx.sum()),'sold':int((y==1).sum()),'scored_events':int(valid.loc[idx,'event_id'].nunique()),
              'unknown':int((~idx).sum()),'metrics':{},'model16_vs_market_leave_one_event_out_log_loss_delta':{}}
        for key,p in probs.items():
            q=p[idx,j]
            part['metrics'][key]={'log_loss':float(log_loss(y[idx],q,labels=[0,1,2])),
                                  'sold_ap':float(average_precision_score(y[idx]==1,q[:,1]))}
        for event in valid.loc[idx,'event_id'].unique():
            sel=idx & valid.event_id.ne(event).to_numpy()
            if not sel.any():
                continue
            losses=[log_loss(y[sel],probs[k][sel,j],labels=[0,1,2]) for k in ('model16_bridge','market_median')]
            part['model16_vs_market_leave_one_event_out_log_loss_delta'][str(event)]=float(losses[0]-losses[1])
        result[str(h)]=part
    return result


def read_pack(name, baseline, pins):
    from train_decision_refresh import load_pack
    path=VALIDATION/'decision_refresh_features'/name
    frame,meta,end,physical=load_pack(path,'demand')
    scope=Path(meta['scope'])
    fair,archive=scope/'holdout_fair_price.joblib',scope/'demand_holdout_predictions.joblib'
    receipt=fair.with_suffix('.json')
    fair_meta=read(receipt)
    paths=[fair,receipt,archive,archive.with_name('demand_holdout_report.json'),scope/'normalized_snapshots.json']
    hashes({p:meta['contract']['guards'][str(p)] for p in paths})
    if (fair_meta['model16_sha256']!=baseline['model_sha256'] or fair_meta['model16_oof_rows']!=0
            or fair_meta['output_sha256']!=sha(fair) or not frame.landmark_at.gt(pd.Timestamp(baseline['training_cutoff'])).all()
            or fair_meta['rows']!=len(frame)):
        raise ValueError('The cached Model16 bridge does not match this historical study')
    fair_table=joblib.load(fair).set_index('ticket_id',verify_integrity=True)
    if not np.array_equal(frame.fair_price,frame.source_ticket_id.map(fair_table.fair_price)):
        raise ValueError('Prepared features differ from the verified fair price values')
    archived=joblib.load(archive)
    keys=['ticket_id','event_id','landmark_at']
    for h in DAYS:
        labels=archived.loc[archived.recipe.eq('multiclass') & archived.horizon_days.eq(h),keys+['true_state']]
        aligned=frame[keys+[f'state_{h}d']].merge(labels,on=keys,how='outer',validate='one_to_one')
        if not aligned[f'state_{h}d'].eq(aligned.true_state).all():
            raise ValueError('Prepared label differs from independently verified archived label')
    norm=read(scope/'normalized_snapshots.json')
    normalized={Path(p):v for p,v in norm['files'].items()}
    hashes(normalized)
    pins.update(normalized)
    pins.update({p:sha(p) for p in [*paths,path/'report.json',path/'features.joblib']})
    return frame,end,physical


def eligible(frame, *, explicit_flag=False):
    p=frame[['price','fair_price','market_price_median']].to_numpy(float)
    flag=frame.is_price_on_request.astype('boolean')
    # API rows can carry a published positive quote even when the separate
    # on-request flag is missing; only an explicit quote source can admit them.
    ask_is_amount=(flag.eq(False).fillna(False) if explicit_flag else
                   (frame.price_source.isin(['event_api','public_detail'])&~flag.fillna(False))).to_numpy(bool)
    return frame.loc[ask_is_amount&np.isfinite(p).all(axis=1)&(p>0).all(axis=1)].copy()


def run(output, threads):
    sys.path.insert(0,str(VALIDATION.parent))
    sys.path.insert(0,str(VALIDATION.parent.parent/'demand_state_model'))
    from demand_rank_candidate import logical_key
    from pooled_demand_hazard import SETTINGS, interval_training, pipeline_probability
    from probability_paths import project_probability_paths
    from snapshot_inputs import pair_identities
    from train_decision_refresh import matured
    from modeling import make_pipeline
    from audit_thesis_november import load

    _,_,pins,_=load()  # establish saved demand outcome and forecast provenance independently
    baseline_path=ROOT/'hybrid_AI_model16/artifacts/incremental_baseline.json'
    baseline=read(baseline_path)
    if baseline['training_rows']!=10150:
        raise ValueError('Expected the original demand-bridge weights, not the thesis price-only weights')
    pins[baseline_path]=sha(baseline_path)
    past_a,past_b,test=[read_pack(n,baseline,pins) for n in PACKS]
    valid,end,_=test
    origin=valid.landmark_at.iloc[0]
    if not max(a[1] for a in (past_a,past_b))<origin or origin+pd.Timedelta(days=7)>end:
        raise ValueError('A training outcome was not known before the test origin or test is immature')
    mapping=pair_identities(list(dict.fromkeys(p for _,_,paths in (past_a,past_b,test) for p in paths)))
    logical=lambda x: pd.Series([logical_key(a,b,mapping) for a,b in zip(x.event_id,x.source_ticket_id)],index=x.index)
    prior=pd.concat([matured(f,'demand',origin,t) for f,t,_ in (past_a,past_b)],ignore_index=True)
    keys=logical(valid)
    text=valid.semantic_text_hash.fillna('').astype(str)
    group=valid.duplicate_group.fillna('').astype(str)
    excluded=logical(prior).isin(keys) | prior.semantic_text_hash.isin(set(text)-{''}) | prior.duplicate_group.isin(set(group)-{''})
    distinct=prior.loc[~excluded].copy()
    training,testing=eligible(distinct),eligible(valid)
    estimates={}
    try:
        _,interval_record=interval_training(training,list(NUMERIC+CATEGORICAL))
        hazard_audit={'valid':True,'counts':interval_record}
    except ValueError as exc:
        if 'lacks confirmed classes' not in str(exc):
            raise
        hazard_audit={'valid':False,'reason':str(exc)}
    # The existing primary demand recipe estimates each horizon on known labels,
    # then projects the four outputs to monotone competing cumulative risks.
    # It does not need a confirmed intermediate state to learn a known horizon.
    train_label_counts={str(h):{str(k):int(training[f'state_{h}d'].eq(k).sum()) for k in (0,1,2)} for h in DAYS}
    for arm in ARMS:
        f=arm_frame(training,arm)
        nums=list(NUMERIC)+(list(REFERENCE) if arm!='ask_only' else [])
        cats=list(CATEGORICAL)
        x=arm_frame(testing,arm)
        raw=[]
        for h in DAYS:
            y=training[f'state_{h}d']
            known=y.ge(0)
            if set(y[known])!={0,1,2}:
                raise ValueError(f'Horizon {h} lacks an observed training state')
            print(f'Fitting {arm} / {h}d: {known.sum():,} confirmed outcomes',flush=True)
            pipeline=make_pipeline(nums,cats)
            pipeline.set_params(**{f'model__{k}':v for k,v in SETTINGS.items()},model__n_jobs=threads)
            pipeline.fit(f.loc[known,nums+cats],y[known])
            raw.append(pipeline_probability((pipeline,),x[nums+cats]))
        p=np.clip(project_probability_paths(np.stack(raw,axis=1)),0,1)
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=2),1.) or (np.diff(p[:,:,1:],axis=1)<-1e-9).any():
            raise ValueError('A price arm has invalid or nonmonotone output probabilities')
        estimates[arm]=p
    strict=testing.index.isin(eligible(testing,explicit_flag=True).index)
    result={'schema':'thesis_source_price_bridge_ablation_v2','purpose':'retrospective matched 3-arm comparison; not new holdout or adoption',
            'model16_bridge_weights_sha256':baseline['model_sha256'],'model16_bridge_training_rows':baseline['training_rows'],
            'source_training_origins':[str(f.landmark_at.iloc[0]) for f,_,_ in (past_a,past_b)],'test_jst':[str(origin),str(end)],
            'train_before_overlap':len(prior),'overlap_removed':int(excluded.sum()),'train_rows':len(training),
            'test_source_rows':len(valid),'test_scored_population_before_outcomes':len(testing),
            'pooled_hazard_support_audit':hazard_audit,'fit_confirmed_states_by_horizon':train_label_counts,
            'recipe':'separate fixed LightGBM per horizon, common cumulative competing-risk projection',
            'features':{'numeric_common':NUMERIC,'categorical_common':CATEGORICAL,'comparison_representation':REFERENCE},
            'scores':score(testing,estimates),
            'explicit_not_on_request_sensitivity':{'population':int(strict.sum()),
              'scores':score(testing.loc[strict],{k:v[strict] for k,v in estimates.items()})},
            'ask_rule':'positive API/detail quote and not explicitly on request',
            'input_sha256':{str(p.relative_to(ROOT)):d for p,d in pins.items()},
            'current_model_overwritten':False}
    hashes(pins)
    with output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--threads',type=int,default=6,choices=range(1,17))
    a=ap.parse_args()
    for h,v in run(a.output,a.threads)['scores'].items():
        print(h,v['confirmed'],v['sold'],v['metrics'])
