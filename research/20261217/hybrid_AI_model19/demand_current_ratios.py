"""An experimental same-snapshot demand recipe with scale-relative inventory."""
import numpy as np
import pandas as pd

from runtime_guard import Gate,MIN_DRIFT_BATCH,MIN_EVENT_ROWS,TAIL_LIMIT

RECIPE='current_snapshot_normalized_inventory'
FIELDS=('relative_ask','relative_market_spread','relative_cheaper_share')
CHECKS=('price','quantity','days_until_event',*FIELDS)


def ratios(frame):
    cols=['price','market_price_median','market_price_q25','market_price_q75',
          'market_active_count','market_cheaper_active_count']
    price,median,lo,hi,n,k=(pd.to_numeric(frame[c],errors='coerce') for c in cols)
    median=median.where(np.isfinite(median)&median.gt(0))
    n=n.where(np.isfinite(n)&n.gt(0)&n.mod(1).eq(0))
    k=k.where(np.isfinite(k)&k.ge(0)&k.le(n)&k.mod(1).eq(0))
    distinct=np.isfinite(lo)&np.isfinite(hi)&lo.gt(0)&hi.ge(lo)&median.between(lo,hi)
    return frame.assign(relative_ask=price.where(np.isfinite(price)&price.gt(0))/median,
                        relative_market_spread=(hi-lo).where(distinct)/median,
                        relative_cheaper_share=k/n)


def supported(x,col):
    limit=(x.between(0,1) if col=='relative_cheaper_share' else
           x.ge(0) if col=='relative_market_spread' else x.gt(0))
    return np.isfinite(x)&limit


def profile_training(frame):
    out={}
    for col in CHECKS:
        x=pd.to_numeric(frame[col],errors='coerce')
        x=x.loc[supported(x,col)]
        if len(x)<MIN_DRIFT_BATCH:
            raise ValueError(f'Not enough training rows with {col}')
        out[col]=np.quantile(x,[.005,.995]).tolist()
    return out


def gate(frame,support,origin):
    """Keep absolute price/quantity/time guards, learn support for the new inventory ratios."""
    if set(support)!=set(CHECKS):
        raise ValueError('Require an explicit ratio-model training profile')
    keys=['ticket_id','event_id','landmark_at']
    if (not frame.index.is_unique or frame[keys].isna().any().any() or frame.duplicated(keys).any()):
        raise ValueError('Source keys must be unique and complete')
    clock=pd.Timestamp(origin)
    o=pd.to_datetime(frame.landmark_at,errors='coerce')
    last=pd.to_datetime(frame.last_observed_at,errors='coerce')
    if pd.isna(clock) or any(x is not None for x in (clock.tzinfo,o.dt.tz,last.dt.tz)):
        raise ValueError('Require the verified normalized source clock')
    valid_clock=o.eq(clock)&last.between(clock-pd.Timedelta(hours=2),clock)
    vals={k:pd.to_numeric(frame[k],errors='coerce') for k in CHECKS}
    complete=pd.concat([supported(v,k) for k,v in vals.items()],axis=1).all(axis=1)
    reason=pd.Series(np.select([~valid_clock,~complete],['stale_or_unverified_source','missing_critical_input'],
                               default=''),index=frame.index)
    initial=reason.eq('')
    tails={}
    for key,(lo,hi) in support.items():
        if not np.isfinite([lo,hi]).all() or lo>hi:
            raise ValueError('Broken normalized inventory support bounds')
        tails[key]=~vals[key].between(lo,hi)
    if initial.sum()<MIN_DRIFT_BATCH:
        reason.loc[initial]='insufficient_rows_for_shift_check'
        return Gate(reason,{})
    stats={}
    for event,rows in frame.loc[initial].groupby('event_id',sort=False):
        rate={key:float(tail.loc[rows.index].mean()) for key,tail in tails.items()}
        failing=[key for key,r in rate.items() if r>TAIL_LIMIT]
        stats[str(event)]={'rows':len(rows),'outside_rate':rate,'shift_fields':failing}
        if len(rows)<MIN_EVENT_ROWS:
            reason.loc[rows.index]='insufficient_event_support'
        elif failing:
            reason.loc[rows.index]='distribution_shift'
    return Gate(reason,stats)
