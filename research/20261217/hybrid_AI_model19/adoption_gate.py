"""Paired aggregate acceptance calculations, independent of model training.

This module cannot certify that an outcome is real or prospective. Use the
evidence-chain verifier and independently reconstructed labels before calling it.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from downstream import calibration
from registration import PROTOCOL, read

CANDIDATE = 'candidate'
KEYS = ['slot','event_id','ticket_id']
WINDOWS = (1,3,5,7)
PRICE_TARGETS = ('reference_price','conditional_sale_price')
PROB_TARGETS = ('demand','alternative')


def check_frame(frame, keys, protocol):
    slots = set(range(1,protocol['final_design']['minimum_nonoverlapping_origins']+1))
    if (frame.empty or frame[keys].isna().any().any() or frame.duplicated(keys).any()
            or set(frame.slot)!=slots):
        raise ValueError('Use every planned slot and exactly one row per key')
    if not pd.api.types.is_bool_dtype(frame.served) or frame.served.isna().any():
        raise ValueError('Explicit served/abstained status is required')


def bootstrap(frame, delta, protocol, width=None):
    """Resample whole slots and keep every outcome paired."""
    cfg=protocol['final_design']['block_bootstrap']
    slots=sorted(frame.slot.unique())
    if len(slots)!=protocol['final_design']['minimum_nonoverlapping_origins']:
        return None
    phi=frame[['slot']].assign(delta=delta)
    phi['h']=frame.horizon_days if width else 0
    p=phi.groupby(['slot','h']).delta.agg(['sum','count'])
    hours=WINDOWS if width else (0,)
    p=p.reindex(pd.MultiIndex.from_product([slots,hours]),fill_value=0)
    values=p['sum'].to_numpy().reshape(len(slots),len(hours))
    counts=p['count'].to_numpy().reshape(len(slots),len(hours))
    idx=np.random.default_rng(cfg['seed']).integers(len(slots),size=(cfg['resamples'],len(slots)))
    n=counts[idx].sum(1)
    ok=(n>0).all(axis=1)
    simulated=(values[idx][ok].sum(1)/n[ok]).mean(1)
    if not len(simulated):
        return None
    q=(1-cfg['confidence'])/2
    return np.quantile(simulated,[q,1-q]).tolist()


def coverage(frame, protocol):
    share={str(k):float(f.served.mean()) for k,f in frame.groupby('slot')}
    return share, min(share.values())>=protocol['operating_gate']['minimum_served_source_fraction']


def count_support(frame,protocol,min_per_slot):
    slots=protocol['final_design']['minimum_nonoverlapping_origins']
    counts=frame.slot.value_counts().reindex(range(1,slots+1),fill_value=0)
    return counts.min()>=min_per_slot and frame.event_id.nunique()>=protocol['final_design']['minimum_event_groups_pooled']


def verdict(reasons, **result):
    return {'passes_on_supplied_outcomes':not reasons,'failed_checks':list(dict.fromkeys(reasons)),
            'requires_separately_verified_prospective_evidence':True,'production_promotion':False,**result}


def price_gate(frame, target, protocol=None):
    protocol=protocol or read(PROTOCOL)
    m=protocol['metrics'][target]
    check_frame(frame,KEYS,protocol)
    share,enough=coverage(frame,protocol)
    y=pd.to_numeric(frame.outcome,errors='raise')
    if (y.notna() & (~np.isfinite(y)|y.le(0))).any():
        raise ValueError('Use missing (not zero) for unconfirmed sale price')
    confirmed=y.notna() & frame.served
    compared=frame.loc[confirmed].copy()
    y=y[confirmed]
    if compared.empty:
        return verdict(['no_confirmed_price_on_served_rows'],coverage_by_slot=share)
    incumbent='frozen_model16' if target=='reference_price' else 'retain_initial_ask'
    models=[CANDIDATE,*m['comparators']]
    predicted=compared[models].astype(float)
    if not np.isfinite(predicted).all().all() or predicted.le(0).any().any():
        raise ValueError('Every eligible confirmed row requires all price predictions')
    errors=predicted.sub(y,axis=0).abs()
    a=errors.mean()
    mape=errors.div(y,axis=0).mean()*100
    difference=errors.candidate-errors[incumbent]
    interval=bootstrap(compared,difference,protocol)
    reasons=[] if enough else ['coverage_per_slot']
    if (len(y)<m['minimum_confirmed_sales_pooled']
            or not count_support(compared,protocol,m['minimum_sales_per_origin'])):
        reasons.append('confirmed_sales_support')
    rel=m.get('minimum_relative_mae_improvement_vs_model16',m.get('minimum_relative_mae_improvement'))
    absolute=m.get('minimum_absolute_mae_improvement_yen_vs_model16',m.get('minimum_absolute_mae_improvement_yen'))
    if a[incumbent]-a.candidate < max(absolute,rel*a[incumbent]):
        reasons.append('primary_improvement_floor')
    if not all(a.candidate<a[v] for v in m['comparators']):
        reasons.append('did_not_beat_all_price_comparators')
    if interval is None or interval[1]>=0:
        reasons.append('paired_uncertainty')
    if mape.candidate>mape[incumbent]+m['maximum_mape_worsening_points']:
        reasons.append('mape_worsened')
    buckets={}
    for bucket,mask in [('low',y.le(m['price_slices_yen'][0])),('high',y.ge(m['price_slices_yen'][1]))]:
        n=int(mask.sum())
        item=buckets[bucket]={'confirmed':n}
        if n<m['minimum_cases_per_price_slice_pooled']:
            reasons.append(f'{bucket}_price_support')
        if n:
            by=errors.loc[mask].mean()
            item['mae_yen']=by.to_dict()
            item['signed_bias_yen']=predicted.loc[mask].sub(y.loc[mask],axis=0).mean().to_dict()
            if by.candidate>by[incumbent]*(1+m['maximum_slice_mae_worsening_relative']):
                reasons.append(f'{bucket}_price_guard')
    sens={}
    for by in ('slot','event_id'):
        sens[by]={str(v):float(difference.loc[compared[by].ne(v)].mean())
                  if compared[by].nunique()>1 else None for v in sorted(compared[by].unique())}
    return verdict(reasons,confirmed_scored=len(y),unknown_sale_rows=int(frame.outcome.isna().sum()),
                   coverage_by_slot=share,mae=a.to_dict(),mape_pct=mape.to_dict(),
                   paired_mae_interval=interval,price_slices=buckets,leave_one_out_delta=sens)


def as_probs(part, column, width):
    raw=part[column]
    if width==2:
        positive=raw.to_numpy(float)
        p=np.column_stack([1-positive,positive])
    else:
        p=np.stack(raw)
    if (p.shape!=(len(part),width) or not np.isfinite(p).all() or (p<0).any() or (p>1).any()
            or not np.allclose(p.sum(1),1,atol=1e-8,rtol=0)):
        raise ValueError(f'Invalid probability for {column}')
    return p


def check_paths(frame, models, width, *, allow_prefix=False):
    rows=frame.sort_values(KEYS+['horizon_days'])
    complete=rows.groupby(KEYS,sort=False).horizon_days.agg(tuple)
    if not complete.map(lambda x:x==WINDOWS).all():
        raise ValueError('Every listing must report or abstain at all four horizons')
    flags=rows.served.to_numpy().reshape(-1,len(WINDOWS))
    if allow_prefix:
        if ((~flags[:,:-1])&flags[:,1:]).any():
            raise ValueError('A cumulative path cannot resume after an abstained horizon')
    elif (flags!=flags[:,:1]).any():
        raise ValueError('A cumulative path cannot be partly served')
    covered=rows.loc[rows.served]
    if covered.empty:
        return
    for model in models:
        p=np.full((len(rows),width),np.nan)
        p[rows.served.to_numpy()]=as_probs(covered,model,width)
        if (np.diff(p.reshape(-1,len(WINDOWS),width)[:,:,1:],axis=1)<-1e-8).any():
            raise ValueError(f'Cumulative probability decreases: {model}')


def probability_gate(frame,target,protocol=None,*,uses_price=True):
    protocol=protocol or read(PROTOCOL)
    m=protocol['metrics'][target]
    check_frame(frame,KEYS+['horizon_days'],protocol)
    incumbent=m['comparators'][0]
    models=[CANDIDATE,*m['comparators']]
    width=3 if target=='demand' else 2
    ap_limit=m.get('maximum_any_horizon_sold_ap_drop',m.get('maximum_any_horizon_ap_drop'))
    if not frame.outcome.isin([-1,*range(width)]).all():
        raise ValueError('Keep unknown outcomes at -1')
    check_paths(frame,models,width,allow_prefix=target=='alternative')
    share,enough=coverage(frame,protocol)
    reasons=[] if enough else ['coverage_per_slot']
    seen=frame.loc[frame.served & frame.outcome.ge(0)].copy()
    scores={}
    differences=[]
    for h in WINDOWS:
        f=seen.loc[seen.horizon_days.eq(h)]
        y=f.outcome.to_numpy(int)
        counts={str(i):int((y==i).sum()) for i in range(width)}
        item=scores[str(h)]={'class_counts':counts,'n':len(f),'unknown':int(
            (frame.horizon_days.eq(h)&frame.outcome.eq(-1)).sum()),'scores':{}}
        if (min(counts.values())<m['minimum_pooled_count_each_confirmed_class_per_horizon']
            or not count_support(f,protocol,m['minimum_known_per_origin_per_horizon'])):
            reasons.append(f'{h}d_class_support')
        if 'minimum_origins_with_each_class_per_horizon' in m and any(
                f.loc[f.outcome.eq(k),'slot'].nunique()<m['minimum_origins_with_each_class_per_horizon']
                for k in range(width)):
            reasons.append(f'{h}d_origin_class_support')
        if not len(f):
            continue
        entry=item['scores']
        ordered=[as_probs(f,name,width) for name in models]
        losses=[]
        for name,p in zip(models,ordered):
            losses.append(-np.log(np.clip(p[np.arange(len(y)),y],np.finfo(float).eps,1.)))
            entry[name]={'log_loss':float(losses[-1].mean()),
                         'brier':float(np.square(np.eye(width)[y]-p).mean()),
                         'ap':float(average_precision_score(y==1,p[:,1])) if len(set(y==1))==2 else None,
                         'calibration':calibration(y,p,1)}
        differences.append(pd.DataFrame({'slot':f.slot.to_numpy(),'event_id':f.event_id.to_numpy(),
                                         'horizon_days':h,'delta':losses[0]-losses[1]}))
        a,b=entry[CANDIDATE],entry[incumbent]
        if a['log_loss']>b['log_loss']+m['maximum_any_horizon_log_loss_worsening']:
            reasons.append(f'{h}d_log_loss_guard')
        if a['brier']>b['brier']+m['maximum_any_horizon_brier_worsening']:
            reasons.append(f'{h}d_brier_guard')
        if a['ap'] is None or b['ap'] is None or a['ap']<b['ap']-ap_limit:
            reasons.append(f'{h}d_average_precision_guard')
        if a['calibration']['ece']>b['calibration']['ece']+protocol['operating_gate']['max_ece_worsening']:
            reasons.append(f'{h}d_calibration_guard')
    totals={}; interval=None; sens={}
    if all(item['scores'] for item in scores.values()):
        totals={k:float(np.mean([item['scores'][k]['log_loss'] for item in scores.values()])) for k in models}
        if totals[CANDIDATE]>totals[incumbent]*(1-m['minimum_relative_macro_improvement_vs_existing']):
            reasons.append('primary_improvement_floor')
        if not totals[CANDIDATE]<totals['fixed_training_prior']:
            reasons.append('fixed_prior_not_beaten')
        if uses_price and totals[CANDIDATE]>totals['matching_candidate_without_price']*(
                1-m['minimum_relative_macro_improvement_vs_no_price_for_adding_price']):
            reasons.append('price_feature_not_justified')
        errors=pd.concat(differences,ignore_index=True)
        interval=bootstrap(errors,errors.delta.to_numpy(),protocol,width=width)
        for by in ('slot','event_id'):
            sens[by]={}
            for key,group in errors.groupby(by):
                rest=errors.loc[errors[by].ne(key)].groupby('horizon_days').delta.mean()
                sens[by][str(key)]=float(rest.mean()) if set(rest.index)==set(WINDOWS) else None
    if interval is None or interval[1]>=0:
        reasons.append('paired_uncertainty')
    per_horizon_coverage={str(h):{str(s):float(group.served.mean())
                           for s,group in frame.loc[frame.horizon_days.eq(h)].groupby('slot')}
                          for h in WINDOWS}
    return verdict(reasons,coverage_by_slot=share,coverage_by_slot_and_horizon=per_horizon_coverage,
                   macro_log_loss=totals,horizons=scores,
                   paired_macro_interval=interval,leave_one_out_delta=sens)


def operating_checks(timing,protocol=None):
    protocol=protocol or read(PROTOCOL)
    gate=protocol['operating_gate']
    cols=['slot','warm_seconds','cached_listings','cold_seconds','semantic_seconds']
    if timing.slot.duplicated().any() or timing[cols].isna().any().any() or set(timing.slot)!=set(range(
            1,protocol['final_design']['minimum_nonoverlapping_origins']+1)):
        raise ValueError('Warm/cold/semantic timing required for every prespecified origin')
    if ((timing.cached_listings<100).any() or not np.isfinite(timing[cols[1:]]).all().all()
            or timing[cols[1:]].lt(0).any().any()):
        raise ValueError('Invalid operational timing')
    estimate=float(np.quantile(1000*timing.warm_seconds/timing.cached_listings,.95))
    return verdict([] if estimate<=gate['max_p95_warm_seconds_per_1000_cached_listings']
                   else ['warm_p95_exceeds_limit'],warm_p95_seconds_per_1000=estimate,
                   cold_seconds=timing.cold_seconds.tolist(),semantic_seconds=timing.semantic_seconds.tolist())


def buy_gate(frame,profile,protocol=None):
    protocol=protocol or read(PROTOCOL)
    m=protocol['metrics']['buy_if_enabled']
    check_frame(frame,KEYS+['horizon_days'],protocol)
    if (set(frame.horizon_days)!=set(WINDOWS) or not frame.true_state.isin([-1,0,1,2]).all()
            or not frame.true_alternative.isin([-1,0,1]).all()):
        raise ValueError('Require certified label classes or unknown over all horizons')
    models=[CANDIDATE,*m['comparators']]
    if not frame.loc[frame.served,models].isin(['buy_now','wait']).all().all():
        raise ValueError('Abstention cannot be scored as if either decision were taken')
    share,enough=coverage(frame,protocol)
    reasons=[] if enough else ['coverage_per_slot']
    known=frame.loc[frame.served&frame.true_state.ge(0)&frame.true_alternative.ge(0)].copy()
    rows={}
    for h in WINDOWS:
        valid=known.loc[known.horizon_days.eq(h)]
        negative=int(valid.true_alternative.eq(0).sum())
        eligible=frame.loc[frame.horizon_days.eq(h)]
        meta=rows[str(h)]={'known':len(valid),'negative_alternative':negative,
                           'source_rows':len(eligible),'abstained':int((~eligible.served).sum()),
                           'unknown_joint':int((eligible.true_state.lt(0)|eligible.true_alternative.lt(0)).sum()),
                           'results':{}}
        if (len(valid)<m['minimum_confirmed_pooled_per_horizon']
                or negative<m['minimum_confirmed_no_offer_per_horizon']
                or not count_support(valid,protocol,1)):
            reasons.append(f'{h}d_joint_support')
        amount=valid.first_offer_savings.to_numpy(float)
        if (not np.isfinite(amount).all() or (amount<0).any()
                or (amount[valid.true_alternative.eq(0)]!=0).any()):
            raise ValueError('First compatible observed offer savings are required')
        if not len(valid):
            continue
        penalty=profile['sold_miss_penalty']*(valid.true_state.eq(1).to_numpy()+
                     profile['deleted_multiplier']*valid.true_state.eq(2).to_numpy())
        for success in m['replacement_success_assumptions']:
            buy=amount*success
            wait=penalty*(1-success*valid.true_alternative.to_numpy())
            losses={k:np.where(valid[k].eq('buy_now'),buy,wait) for k in models}
            means={k:float(x.mean()) for k,x in losses.items()}
            intervals={k:bootstrap(valid,losses[CANDIDATE]-losses[k],protocol)
                       for k in m['comparators']}
            sensitivity={}
            for comparator in m['comparators']:
                delta=valid[['slot','event_id']].assign(delta=losses[CANDIDATE]-losses[comparator])
                total=float(delta.delta.sum())
                sensitivity[comparator]={}
                for by in ('slot','event_id'):
                    groups=delta.groupby(by).delta.agg(['sum','size'])
                    sensitivity[comparator][by]={str(key):float((total-subtotal)/(len(delta)-size))
                        if size<len(delta) else None for key,subtotal,size in groups.itertuples()}
            meta['results'][str(success)]={'mean_proxy_yen':means,'paired_intervals_vs':intervals,
                                           'leave_one_out_delta':sensitivity}
            if (means[CANDIDATE]>=min(means[k] for k in m['comparators'])*
                    (1-m['minimum_relative_gain_vs_best_baseline'])
                    or any(t is None or t[1]>=0 for t in intervals.values())):
                reasons.append(f'{h}d_no_robust_proxy_gain_{success}')
    return verdict(reasons,proxy_not_actual_purchases=True,coverage_by_slot=share,horizons=rows)
