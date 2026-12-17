"""Recompute the thesis's saved prediction metrics without fitting or changing models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PRICE = ROOT/'hybrid_AI_model16/artifacts_history/production_20260912_162531_555330'
VALIDATION = ROOT/'decision_support_models/future_validation/artifacts'
STRICT = VALIDATION/'strict_20261107_181924_438554'
REFINED = VALIDATION/'demand_refinement_20261108_160433_027933'
M19 = ROOT/'hybrid_AI_model19/artifacts'
DAYS = (1, 3, 5, 7)
P = ['p_active', 'p_sold', 'p_deleted']


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check(observed, recorded, label):
    if not np.isclose(observed,recorded,rtol=2e-9,atol=2e-9):
        raise ValueError(f'{label}: computed {observed}, archived {recorded}')


def regression(y, p):
    y,p = (np.asarray(x,float) for x in (y,p))
    if not len(y) or not np.isfinite([y,p]).all() or (y<=0).any():
        raise ValueError('Expected nonempty, valid price predictions')
    delta = p-y
    abs_error=np.abs(delta)
    ratio=abs_error/y
    return {'count':len(y),'mae_yen':float(abs_error.mean()),'rmse_yen':float(np.mean(delta**2)**.5),
            'mape_pct':float(100*ratio.mean()),'mdape_pct':float(100*np.median(ratio)),
            'wmape_pct':float(100*abs_error.sum()/y.sum()),'within_20_pct':float(100*(ratio<=.2).mean()),
            'r2':float(1-(delta**2).sum()/((y-y.mean())**2).sum()),'bias_yen':float(delta.mean())}


def prices(inputs):
    r,o,k,t=(PRICE/'evaluation_model16.json',PRICE/'oof_predictions_model16.csv',
             PRICE/'incremental_evaluation/latest_evaluation.json',PRICE/'incremental_evaluation/latest_predictions.csv')
    inputs.extend([r,o,k,t])
    proto=read(r)
    x=pd.read_csv(o,dtype={'ticket_id':str})
    if x.ticket_id.duplicated().any() or sorted(x.fold.unique())!=list(range(5)):
        raise ValueError('Price OOF must assign one fold per ticket')
    if len(x)!=9353 or proto['qwen_used']:
        raise ValueError('This is not the version described in chapter 7')
    out={}
    names={'pred_primary':'global_convex_ensemble','pred_lgbm_log_mae':'lgbm_log_mae',
           'pred_lgbm_raw_mape':'lgbm_raw_mape','pred_catboost_raw_mae':'catboost_raw_mae','pred_bert_ridge':'bert_ridge'}
    for col,method in names.items():
        out[method]=regression(x.true_price,x[col])
        for key,value in out[method].items():
            check(value,proto['candidates'][method][key],f'{method}/{key}')
    # Baseline on exactly the same folds, without using the scored fold's sale prices.
    medians={i:float(x.loc[x.fold.ne(i),'true_price'].median()) for i in sorted(x.fold.unique())}
    out['fold_training_global_median']=regression(x.true_price,x.fold.map(medians))
    inc=pd.read_csv(t,dtype={'logical_ticket_id':str})
    future=inc.loc[inc.strict_future.eq(True)]
    if len(future)!=279 or future.logical_ticket_id.duplicated().any():
        raise ValueError('Expected unique 279 first-observed-after-cutoff prices')
    price_meta=read(k)
    if not pd.to_datetime(future.first_observed_at).gt(pd.Timestamp(price_meta['training_cutoff'])).all():
        raise ValueError('An alleged new listing precedes the frozen cutoff')
    out['strict_future']=regression(future.price,future.prediction)
    for key,value in out['strict_future'].items():
        check(value,price_meta['strict_future_metrics'][key],f'future/{key}')
    out['future_training_global_median']=regression(future.price,np.repeat(x.true_price.median(),len(future)))
    return out


def clean_states(path, classes, target):
    frame=pd.read_csv(path,dtype={'ticket_id':str,'event_id':str})
    keys=['event_id','ticket_id','landmark_at','horizon_days']
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f'Duplicate or missing decision evaluation key: {path.name}')
    if not frame[target].isin([-1,*classes]).all():
        raise ValueError(f'Unexpected labels in {path.name}')
    return frame


def demand(frame):
    out={}
    for h in DAYS:
        group=frame.loc[frame.horizon_days.eq(h)]
        valid=group.loc[group.true_state.ge(0)]
        y=np.asarray(valid.true_state,int)
        p=valid[P].to_numpy(float)
        if len(y)==0 or not np.isfinite(p).all() or (p< -1e-12).any() or not np.allclose(p.sum(1),1):
            raise ValueError(f'Bad demand probability for {h} days')
        guess=p.argmax(axis=1)
        cm=confusion_matrix(y,guess,labels=(0,1,2))
        probs=np.clip(p,1e-15,1)
        p_sold=p[:,1]
        out[str(h)]={'rows':len(y),'unknown':len(group)-len(y),'confusion_true_by_pred':cm.tolist(),
            'accuracy':float((guess==y).mean()),'always_active_accuracy':float((y==0).mean()),
            'sold_count':int((y==1).sum()),'sold_true_positive':int(cm[1,1]),
            'sold_recall':float(cm[1,1]/cm[1].sum()),'sold_auc':float(roc_auc_score(y==1,p_sold)),
            'sold_ap':float(average_precision_score(y==1,p_sold)),
            'log_loss':float(-np.log(probs[np.arange(len(y)),y]).mean()),
            'brier':float(np.square(np.eye(3)[y]-p).mean())}
    return out


def alternatives(frame):
    out={}
    for h in DAYS:
        f=frame.loc[frame.horizon_days.eq(h)]
        known=f.loc[f.true_alternative.ge(0)]
        y=known.true_alternative.to_numpy(int)
        p=known.p_alternative.to_numpy(float)
        if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
            raise ValueError('No invalid probabilities in known alternative labels')
        counts=np.bincount(y,minlength=2)
        both=bool(counts.all())
        out[str(h)]={'known':len(y),'unknown':len(f)-len(y),'negative':int(counts[0]),'positive':int(counts[1]),
            'accuracy_at_half':float(((p>=.5)==y).mean()) if len(y) else None,
            'roc_auc':float(roc_auc_score(y,p)) if both else None,
            'average_precision':float(average_precision_score(y,p)) if both else None,
            'both_classes_available':both}
    return out


def buy(path, recorded):
    f=pd.read_csv(path,dtype={'ticket_id':str})
    out={}
    profiles={'safety':(15000.,.5),'balanced':(7500.,.35),'savings':(2500.,.2)}
    for name,(penalty,ratio) in profiles.items():
        out[name]={}
        for h in DAYS:
            g=f.loc[f.profile.eq(name)&f.horizon_days.eq(h)&f.true_state.isin([0,1,2])&f.true_alternative.isin([0,1])]
            if g.duplicated(['event_id','ticket_id','landmark_at']).any():
                raise ValueError('Buy review requires each listing once per horizon/profile')
            count=g.true_alternative.value_counts().to_dict()
            if not all(count.get(k,0)>0 for k in (0,1)):
                out[name][str(h)]={'status':'not_scored_in_saved_buy_export' if g.empty else 'insufficient_two_classes',
                                   'scorable_rows_in_export':len(g)}
                continue
            pay=g.potential_savings.fillna(0).clip(lower=0)
            wait=(g.true_state.eq(1)*penalty+g.true_state.eq(2)*penalty*ratio)*(1-g.true_alternative)
            loss=np.select([g.action.eq('buy_now'),g.action.eq('wait')],[pay,wait],default=(pay+wait)/2)
            old=recorded['profiles'][name][str(h)]
            for value,key in ((len(g),'rows'),(loss.mean(),'mean_regret_yen')):
                check(value,old[key],f'{name} {h}/{key}')
            for value,key in ((wait.mean(),'always_wait'),(pay.mean(),'always_buy')):
                check(value,old[key]['mean_regret_yen'],f'{name} {h}/{key}')
            out[name][str(h)]={'status':'scored_proxy_only','n':len(g),'policy':float(loss.mean()),
                                'always_wait':float(wait.mean()),'always_buy':float(pay.mean())}
    return out


def main(output):
    inputs=[]
    p=prices(inputs)
    old,cal,alt,b,r=(STRICT/'demand_predictions.csv',REFINED/'candidate_predictions.csv',
        STRICT/'alternative_predictions.csv',STRICT/'buy_predictions.csv',STRICT/'buy_report.json')
    strict_report=STRICT/'strict_report.json'
    inputs.extend([old,cal,alt,b,r,strict_report,STRICT/'manifest.json',REFINED/'manifest.json',REFINED/'refinement_report.json'])
    if any(read(path)['status']!='completed' for path in (STRICT/'manifest.json',REFINED/'manifest.json')):
        raise ValueError('Do not use an incomplete validation archive')
    raw=clean_states(old,(0,1,2),'true_state')
    refined=clean_states(cal,(0,1,2),'true_state')
    key=['event_id','ticket_id','landmark_at','horizon_days','true_state']
    known=lambda f:f.loc[f.true_state.ge(0),key].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(known(raw),known(refined))
    a,d=demand(raw),demand(refined)
    original=read(strict_report)['models']
    for h in DAYS:
        rec=original['demand']['horizons'][str(h)]
        for item in (a,d):
            check(item[str(h)]['rows'],rec['labelled_rows'],'demand known')
        check(d[str(h)]['unknown'],rec['unknown_rows'],'demand unknown')
        a[str(h)]['unknown']=rec['unknown_rows']
    check(d['3']['sold_auc'],.8817168428169816,'refined 3d AUC')
    check(d['3']['sold_recall'],40/136,'refined 3d recall')
    alt_results=alternatives(clean_states(alt,(0,1),'true_alternative'))
    for day,(negative,positive) in zip(DAYS,((122,495),(79,1321),(0,1380),(0,1335))):
        check(alt_results[str(day)]['negative'],negative,'replacement negatives')
        check(alt_results[str(day)]['positive'],positive,'replacement positives')
        alt_results[str(day)]['unknown']=original['alternative']['horizons'][str(day)]['unknown_rows']
    buys=buy(b,read(r))
    local_archives=[M19/name for name in ('paired_price_with_qwen_20261127_20261204.json',
        'demand_price_bridge_20261127_20261204.json','development_labels_20261127_20261204_turnover_guard.json')]
    inputs.extend(local_archives)
    if any(read(path).get('adoption_verified') for path in local_archives):
        raise ValueError('Late development files must not assert final adoption')
    report={'status':'archived_predictions_recomputed_not_retrained','model16_historical_price':p,
            'demand_original':a,'demand_refined':d,'alternative':alt_results,'buy_proxy':buys,
            'late_development_reports_only':[x.name for x in local_archives],
            'prospective_deployment_or_purchases_validated':False,
            'inputs_sha256':{str(path.relative_to(ROOT)):sha(path) for path in inputs}}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print(f'Price: OOF {p["global_convex_ensemble"]["count"]}; strict later {p["strict_future"]["count"]}; '
          f'demand 3d {d["3"]["sold_true_positive"]}/{d["3"]["sold_count"]}; all input archives recorded')


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--output',type=Path,required=True)
    main(arg.parse_args().output)
