"""Fixed-budget ranking, evidence coverage and conditional weakness diagnostics."""
import math
import numpy as np
import pandas as pd
from strict_summary import score

PROBABILITIES = ['p_active','p_sold','p_deleted']
KEYS = ['ticket_id','landmark_at','horizon_days']


def validate_predictions(frame):
    required = set(KEYS+PROBABILITIES+['event_id','true_state','horizon_complete'])
    if not required.issubset(frame):
        raise ValueError('Missing demand prediction columns')
    if frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any():
        raise ValueError('Duplicate or missing demand keys')
    p=frame[PROBABILITIES].to_numpy(float)
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1+1e-12).any()
            or not np.allclose(p.sum(1),1,atol=1e-7,rtol=0)):
        raise ValueError('Invalid demand probability distribution')
    if not frame.true_state.isin([-1,0,1,2]).all():
        raise ValueError('Unknown demand label is -1; never coerce it to active')


def ranking_at_fraction(frame, fraction=.1):
    """Select on ALL predictions first, then disclose unobserved outcomes.

    Selecting only known labels would use future evidence to change the alert
    list. A tied boundary is explicit; stable ID breaks ties, not labels.
    """
    if not 0 < fraction <= 1 or frame.empty:
        raise ValueError('Ranking requires rows and fraction in (0,1]')
    validate_predictions(frame)
    budgets=[]
    parts=[]
    for time,part in frame.groupby('landmark_at'):
        n=math.ceil(len(part)*fraction)
        ordered=part.sort_values(['p_sold','ticket_id'],ascending=[False,True],kind='stable')
        selected=ordered.iloc[:n]
        threshold=float(selected.p_sold.iloc[-1])
        tied=part.p_sold.eq(threshold)
        budgets.append({'landmark_at':str(time),'predictions':len(part),'selected':n,
                        'boundary_probability':threshold,'boundary_tied_rows':int(tied.sum()),
                        'tie_break':'stable ticket ID, not outcomes'})
        parts.append(selected)
    chosen=pd.concat(parts)
    known=frame[frame.true_state.ge(0)]
    observed=chosen[chosen.true_state.ge(0)]
    sold=int(known.true_state.eq(1).sum())
    captured=int(observed.true_state.eq(1).sum())
    prevalence=float(known.true_state.eq(1).mean()) if len(known) else None
    precision=captured/len(observed) if len(observed) else None
    return {'fraction':fraction,'prediction_rows':len(frame),'selected_rows':len(chosen),
        'selected_labelled_rows':len(observed),'selected_unknown_rows':len(chosen)-len(observed),
        'selected_observed_fraction':len(observed)/len(chosen),
        'all_labelled_rows':len(known),'all_unknown_rows':len(frame)-len(known),
        'all_observed_sold_rows':sold,'selected_observed_sold_rows':captured,
        'observed_precision':precision,'observed_sold_capture':captured/sold if sold else None,
        'labelled_population_sold_rate':prevalence,
        'observed_precision_lift':precision/prevalence if prevalence and precision is not None else None,
        'precision_lower_bound_all_selected':captured/len(chosen),
        'precision_upper_bound_all_selected':(captured+len(chosen)-len(observed))/len(chosen),
        'budgets':budgets,'scope':'conditional on observed labels; unknowns not counted as negatives'}


def labelled_score(frame):
    valid=frame[frame.true_state.ge(0)]
    return score(valid.true_state.to_numpy(int),valid[PROBABILITIES].to_numpy(float)) if len(valid) else None


def group_diagnostics(frame, feature_context=None):
    """Evaluate real categories; no target-price segmentation or model splitting."""
    keys=['event_id']
    f=frame.copy()
    if feature_context is not None:
        columns=[c for c in ['ticket_id','landmark_at','days_until_event','name_type',
                              'semantic_seat_level','semantic_identity_check'] if c in feature_context]
        context=feature_context[columns]
        if context.duplicated(['ticket_id','landmark_at']).any():
            raise ValueError('Feature context duplicates prediction keys')
        f=f.merge(context,on=['ticket_id','landmark_at'],how='left',validate='many_to_one')
        keys += [c for c in ['name_type','semantic_seat_level','semantic_identity_check'] if c in f]
    result={}
    for field in keys:
        rows=[]
        for value,part in f.groupby(field,dropna=False):
            known=part[part.true_state.ge(0)]
            rows.append({'value':None if pd.isna(value) else str(value),'prediction_rows':len(part),
                         'labelled_rows':len(known),'unknown_rows':len(part)-len(known),
                         'observed_sold_rows':int(known.true_state.eq(1).sum()),
                         'small_sample':bool(len(known)<40 or known.true_state.eq(1).sum()<10),
                         'metrics':labelled_score(part)})
        result[field]=rows
    if 'days_until_event' in f:
        known=f[f.true_state.ge(0)]
        result['continuous_days_until_event']={'labelled_rows':len(known),
            'spearman_with_absolute_sold_probability_error':
                finite_correlation(known.days_until_event,
                    (known.p_sold-known.true_state.eq(1).astype(float)).abs()),
            'note':'Descriptive association, not a causal feature ablation or separate model'}
    return result


def finite_correlation(a,b):
    values=pd.DataFrame({'a':a,'b':b}).replace([np.inf,-np.inf],np.nan).dropna()
    if len(values)<3 or values.a.nunique()<2 or values.b.nunique()<2:
        return None
    value=values.a.corr(values.b,method='spearman')
    return float(value) if np.isfinite(value) else None
