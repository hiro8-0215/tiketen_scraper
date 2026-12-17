"""Join independent outcome tables to locked forecast keys without imputing labels."""
import numpy as np
import pandas as pd

from adoption_gate import KEYS, PRICE_TARGETS


def attach_outcomes(task, forecasts, labels, origin):
    """The caller must already have verified both source and target evidence.

    Labels are enumerated for every source key. Missing keys are not silently
    dropped, so the accuracy denominator cannot change during comparison.
    """
    if task not in (*PRICE_TARGETS,'demand','alternative','buy_policy'):
        raise ValueError('Unknown task')
    keys=KEYS if task in PRICE_TARGETS else KEYS+['horizon_days']
    fields=(
        ['observed_outcome_at','outcome'] if task in PRICE_TARGETS else
        ['observed_outcome_at','true_state','true_alternative','first_offer_savings'] if task=='buy_policy'
        else ['observed_outcome_at','outcome'])
    if not set(keys+fields).issubset(labels.columns):
        raise ValueError('Explicit evidence-linked labels are missing columns')
    if set(fields)&set(forecasts):
        raise ValueError('Outcome-derived fields present at forecast time')
    for f in (forecasts,labels):
        if f[keys].isna().any().any() or f.duplicated(keys).any():
            raise ValueError('Duplicate or absent evidence-linked key')
    x=forecasts.merge(labels[keys+fields],on=keys,how='outer',validate='one_to_one',indicator=True)
    if not x._merge.eq('both').all():
        raise ValueError('Projections and outcome tables do not cover the same source keys')
    t=pd.to_datetime(x.observed_outcome_at,errors='coerce',utc=True)
    start=pd.Timestamp(origin)
    if start.tzinfo is None:
        raise ValueError('Use normalized timezone-aware origin')
    if task not in PRICE_TARGETS and not x.horizon_days.isin([1,3,5,7]).all():
        raise ValueError('Unsupported outcome horizon')
    h=7 if task in PRICE_TARGETS else x.horizon_days.astype(int)
    limit=start+pd.to_timedelta(h,unit='D')
    if task in PRICE_TARGETS:
        real=pd.to_numeric(x.outcome,errors='raise')
        if (real.notna()&(~np.isfinite(real)|real.le(0))).any():
            raise ValueError('Unconfirmed price is missing, not a number')
        confirmed=real.notna()
    elif task=='buy_policy':
        if not x.true_state.isin([-1,0,1,2]).all() or not x.true_alternative.isin([-1,0,1]).all():
            raise ValueError('Explicit unknowns in both outcome dimensions are required')
        confirmed=x.true_state.ge(0)&x.true_alternative.ge(0)
    else:
        if not x.outcome.isin([-1,0,1,2] if task=='demand' else [-1,0,1]).all():
            raise ValueError('Unsupported or omitted observed outcome')
        confirmed=x.outcome.ge(0)
    inside=t.notna()&t.gt(start)&t.le(limit)
    if (confirmed&~inside).any():
        raise ValueError('Outcome event time exceeds its prespecified observation window')
    return x.drop(columns=['_merge','observed_outcome_at'])
