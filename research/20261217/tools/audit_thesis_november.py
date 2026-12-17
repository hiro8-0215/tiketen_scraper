"""Verify the archived November holdout and diagnose class/decision sensitivity."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from audit_thesis_evaluation import ROOT, VALIDATION, DAYS, P, check, read, sha

ARCHIVE=VALIDATION/'future_holdout_semantics/27b2d135d4e3c4c368ec'
SOURCE=VALIDATION/'future_holdout_semantics/origin_only_1d82287a703ce3d85017'
ROUND=ARCHIVE/'frozen_round/15db1cdbbdc1ae3456b7'
REGISTRY=VALIDATION/'frozen_candidate_round/55cc812741f31c708500'
FIRST_OFFER=VALIDATION/'first_offer_replay/fc4eca51e1016735deb9'
KEYS=['origin','landmark_at','event_id','ticket_id','horizon_days']
PROFILES={'safety':(15000.,.50),'balanced':(7500.,.35),'savings':(2500.,.20)}


def hashes(files):
    for p,expected in files.items():
        if sha(p)!=expected:
            raise ValueError(f'Archive provenance mismatch: {p.name}')
    return files


def load():
    comparison=read(ROUND/'report.json')
    registers=read(REGISTRY/'origin.json')
    verification=read(ARCHIVE/'holdout_verification.json')
    prospective=read(ARCHIVE/'prospective_reproduction.json')
    buy_sealed=read(ARCHIVE/'prospective_buy_reproduction.json')
    buy_receipt=read(SOURCE/'buy_origin_report.json')
    first=read(FIRST_OFFER/'report.json')
    start,end=map(pd.Timestamp,comparison['jst'])
    if (comparison['status']!='compared_not_promoted' or comparison['actual_purchases_observed'] is not False
            or str(start)!=registers['observed_origin_jst'] or end<start+pd.Timedelta(days=7)
            or prospective['status']!='prospective_predictions_reproduced' or prospective['pending']
            or buy_sealed['status']!='prospective_buy_actions_reproduced'
            or buy_sealed['origin_jst']!=str(start)
            or buy_sealed['comparison_sha256']!=sha(ROUND/'report.json')
            or Path(comparison['first_offer_evidence']).resolve()!=FIRST_OFFER/'report.json'
            or first['actual_purchase_execution_observed'] is not False
            or buy_receipt['observed_outcome_files_read']!=0):
        raise ValueError('A mature, pre-archived comparison is required')
    poll_hours={}
    required={ARCHIVE/name:digest for name,digest in verification['input_hashes'].items()}
    maturity=(start+pd.Timedelta(days=1)).tz_localize('Asia/Tokyo')
    for name in ('demand','alternative','buy'):
        receipt=buy_receipt if name=='buy' else prospective['checks'][name]
        before=pd.Timestamp(receipt['sealed_at_utc'])
        if not pd.Timestamp(registers['registered_at_utc'])<=before<maturity:
            raise ValueError(f'{name} was not sealed before the first horizon matured')
        poll_hours[name]=float((before-start.tz_localize('Asia/Tokyo')).total_seconds()/3600)
        suffix='actions' if name=='buy' else 'predictions'
        required[SOURCE/f'{name}_origin_{suffix}.joblib']=receipt['actions_sha256' if name=='buy' else 'sha256']
        if name!='buy' and (prospective['paired'][name]['max_abs_probability_difference']!=0 or
                prospective['paired'][name]['evaluation_receipt_sha256']!=sha(ARCHIVE/'holdout_verification.json')):
            raise ValueError('No exact scored probability reconciliation')
    required.update({ROUND/(k+'.joblib'):v for k,v in comparison['policy_output_sha256'].items()})
    required[FIRST_OFFER/'outcomes.joblib']=first['outcomes_sha256']
    hashes(required)
    supporting=(ROUND/'report.json',ARCHIVE/'holdout_verification.json',ARCHIVE/'prospective_reproduction.json',
        ARCHIVE/'prospective_buy_reproduction.json',SOURCE/'buy_origin_report.json',FIRST_OFFER/'report.json',
        REGISTRY/'contract.json',REGISTRY/'origin.json')
    required.update({p:sha(p) for p in supporting})
    return comparison,read(REGISTRY/'contract.json'),required,poll_hours


def matched(a,b,y):
    c=KEYS+[y,'horizon_complete']
    for f in (a,b):
        if f[c].isna().any().any() or f.duplicated(KEYS).any():
            raise ValueError('Nonunique or missing action evaluation fields')
    x,z=(f[c].sort_values(KEYS).reset_index(drop=True) for f in (a,b))
    pd.testing.assert_frame_equal(x,z,check_exact=True)


def alt(a, contract, report):
    cases=[]
    target='true_alternative'
    variants=contract['components']['alternative']
    for horizon in DAYS:
        x=a.loc[a.horizon_days.eq(horizon)]
        first=x.loc[x.recipe.eq(variants['baseline'])]
        second=x.loc[x.recipe.eq(variants['candidate'])]
        matched(first,second,target)
        called=first.loc[first[target].ge(0)]
        absent=called.loc[called[target].eq(0)]
        majority=float(called[target].mean())
        item={'days':horizon,'population':len(first),'known':len(called),'none':len(absent),
              'none_events':int(absent.event_id.nunique()),'unknown':len(first)-len(called),
              'all_yes_accuracy_known':majority,'score':{}}
        for name,f in (('baseline',first),('candidate',second)):
            known=f.loc[f[target].ge(0)]
            y=known[target].to_numpy(int)
            p=known.p_alternative.to_numpy(float)
            if not np.isin(y,[0,1]).all() or len(np.unique(y))!=2 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
                raise ValueError('Cannot score an invalid or one-class confirmed set here')
            sq=(p-y)**2
            metrics={'log_loss':float(log_loss(y,p,labels=[0,1])),'brier':float(sq.mean()),
                     'brier_absent_only':float(sq[y==0].mean()),'brier_appeared_only':float(sq[y==1].mean()),
                     'brier_class_balanced':float((sq[y==0].mean()+sq[y==1].mean())/2),
                     'roc_auc':float(roc_auc_score(y,p)), 'absence_ap':float(average_precision_score(1-y,1-p))}
            saved=report['comparison']['alternative'][str(horizon)]['metrics'][variants[name]]
            for k,v in (('rows',len(known)),('no_offer',len(absent)),('no_offer_events',item['none_events']),
                        ('brier',metrics['brier']),('log_loss',metrics['log_loss'])):
                check(v,saved[k],f'alternative {name} {horizon} {k}')
            item['score'][name]=metrics
        cases.append(item)
    return cases


def demand(d,contract,report):
    out=[]
    recipes=contract['components']['demand']
    if not all(pd.api.types.is_bool_dtype(d[k]) for k in ('seen_training_ticket','seen_training_description')):
        raise ValueError('Expected explicit training match flags')
    for h in DAYS:
        pool=d.loc[d.horizon_days.eq(h)&~(d.seen_training_ticket|d.seen_training_description)]
        a,b=[pool.loc[pool.recipe.eq(recipes[k])] for k in ('baseline','candidate')]
        matched(a,b,'true_state')
        item={'days':h,'full_unseen':len(a),'score':{}}
        for k,f in (('baseline',a),('candidate',b)):
            kknown=f.loc[f.true_state.ge(0)]
            y=kknown.true_state.to_numpy(int)
            p=kknown[P].to_numpy(float)
            check(len(kknown),report['comparison']['demand'][str(h)]['metrics'][recipes[k]]['rows'],'demand known')
            values={'known':len(y),'sold':int((y==1).sum()),'log_loss':float(log_loss(y,p,labels=[0,1,2])),
                    'sold_ap':float(average_precision_score(y==1,p[:,1]))}
            for m,v in values.items():
                check(v,report['comparison']['demand'][str(h)]['metrics'][recipes[k]]['rows' if m=='known' else m],m)
            item['score'][k]=values
        out.append(item)
    return out


def delta(frame, penalty, deletion, q):
    savings=np.where(frame.true_alternative.eq(1),frame.first_alternative_savings,0.)
    if not np.isfinite(savings).all() or (savings<0).any():
        raise ValueError('Invalid confirmed first-offer saving')
    miss=(frame.true_state.eq(1)*penalty+frame.true_state.eq(2)*penalty*deletion)
    wait=miss*(1.-q*frame.true_alternative)
    now=q*savings
    loss=np.select([frame.action.eq('buy_now'),frame.action.eq('wait')],[now,wait],default=(now+wait)/2)
    return np.array(loss),wait.to_numpy(float)


def buy(actions,direct,outcomes,report):
    direct=direct.loc[direct.method.eq('selected')].assign(recipe='direct_buy')
    cols=KEYS+['profile','recipe','action','true_state','true_alternative']
    full=pd.concat([actions[cols],direct[cols]],ignore_index=True)
    if (full.duplicated(KEYS+['profile','recipe']).any() or outcomes.duplicated(KEYS).any()
            or not full.action.isin(['buy_now','wait','uncertain']).all() or set(full.profile)!=set(PROFILES)):
        raise ValueError('Duplicate or invalid actions or labels')
    labeled=outcomes[KEYS+['true_state','true_alternative','first_alternative_savings']]
    joined=full.merge(labeled,on=KEYS,how='left',validate='many_to_one',indicator=True,suffixes=('', '_end'))
    for field in ('true_state','true_alternative'):
        if not joined[field].eq(joined[field+'_end']).all():
            raise ValueError(f'Mismatched buy outcomes for {field}')
    if not joined._merge.eq('both').all():
        raise ValueError('A frozen action did not find its final observations')
    results=[]
    for h in DAYS:
        all_h=outcomes.loc[outcomes.horizon_days.eq(h)]
        g=joined.loc[joined.horizon_days.eq(h)&joined.true_state.ge(0)&joined.true_alternative.ge(0)]
        pairs=all_h.loc[all_h.true_state.ge(0)&all_h.true_alternative.ge(0)]
        item={'days':h,'population':len(all_h),'known':len(pairs),'unknown':len(all_h)-len(pairs),
              'none':int(pairs.true_alternative.eq(0).sum()),'events':int(pairs.event_id.nunique()),'methods':[]}
        for (profile,name),part in g.groupby(['profile','recipe']):
            s=report['comparison']['buy'][str(h)]['profiles'][profile][name]['loss']
            check(len(part),len(pairs),'buy must use identical known-pair coverage')
            by_q={}
            for q in (0.,.50,.75,1.):
                loss,baseline=delta(part,*PROFILES[profile],q)
                change=(loss-baseline)
                by_q[str(q)]=float(change.mean())
                if str(q) in s:
                    check(loss.mean(),s[str(q)]['mean_regret_yen'],f'{profile}/{h}/{name}/{q}')
                if q in (.5,.75):
                    check(baseline.mean(),report['comparison']['buy'][str(h)]['profiles'][profile][
                        'always_wait']['loss'][str(q)]['mean_regret_yen'],'reconstructed wait loss')
            lo,hi=(by_q[q] for q in ('0.0','1.0'))
            # Each row has affine loss in q; averaging preserves linearity.
            for q in (.5,.75):
                check(by_q[str(q)],(1-q)*lo+q*hi,'affine sensitivity')
            cross=-lo/(hi-lo) if hi!=lo else None
            item['methods'].append({'profile':profile,'policy':name,'delta_vs_wait_yen':by_q,
                                    'crossing_success':cross if cross is not None and 0<=cross<=1 else None})
        results.append(item)
    return results


def run(output):
    cmp,contract,orig,polls=load()
    get=lambda directory,name:joblib.load(directory/(name+'.joblib'))
    results={'schema':'thesis_supplementary_november_saved_holdout_v1','jst':cmp['jst'],
             'forecast_sealed_hours_after_origin':polls,'not_a_multiorigin_adoption_test':True,
             'actual_purchases_observed':False,'requirements':contract['gates'],
             'input_sha256':{str(p.relative_to(ROOT)):v for p,v in orig.items()},
             'alternative':alt(get(ARCHIVE,'alternative_holdout_predictions'),contract,cmp),
             'demand':demand(get(ARCHIVE,'demand_holdout_predictions'),contract,cmp),
             'buy':buy(get(ROUND,'policies'),get(ROUND,'direct_policy'),get(FIRST_OFFER,'outcomes'),cmp)}
    hashes(orig)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as file:
        json.dump(results,file,ensure_ascii=False,indent=2,allow_nan=False)
        file.write('\n')
    for a,b in zip(results['alternative'],results['buy']):
        print(a['days'],'days:',a['none'],'alternate negatives across',a['none_events'],'events;',b['known'],'buy pairs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
