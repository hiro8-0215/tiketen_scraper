"""Market features based on relative price and inventory composition."""

import numpy as np
import pandas as pd

DAYS = (1, 3, 7)
DROP = {'market_active_count','market_prior_sold_count','market_cheaper_active_count',
        'market_price_min','market_price_median','market_price_q25','market_price_q75',
        'market_prior_sold_median','market_price_spread',
        *(f'market_{action}_{h}d' for action in ('new','sold','deleted') for h in DAYS)}
INVENTORY = ('inventory_3d_turnover','inventory_3d_new_share')


def add_ratios(frame):
    x = frame.copy()
    active = pd.to_numeric(x.market_active_count, errors='coerce').where(lambda v: v.gt(0))
    median = pd.to_numeric(x.market_price_median, errors='coerce').where(lambda v: v.gt(0))
    for h in DAYS:
        c = {key: pd.to_numeric(x[f'market_{key}_{h}d'], errors='coerce').where(lambda v: v.ge(0))
             for key in ('new','sold','deleted')}
        denominator = active + c['new'] + c['sold'] + c['deleted']
        x[f'inventory_{h}d_turnover'] = (c['sold']+c['deleted']) / denominator
        x[f'inventory_{h}d_new_share'] = c['new'] / denominator
        x[f'inventory_{h}d_sold_share'] = c['sold'] / denominator
    x['inventory_price_spread'] = (x.market_price_q75-x.market_price_q25)/median
    x['inventory_min_price_relative'] = x.market_price_min/median
    if 'market_cheaper_active_count' in x:
        x['inventory_cheaper_share'] = x.market_cheaper_active_count/active
    return x


def normalized_columns(numeric, transformed):
    return [c for c in numeric if c not in DROP] + [c for c in transformed if c.startswith('inventory_')]


def apply_mix(p, prior, weight):
    prior = np.asarray(prior,float)
    if not 0 <= weight <= 1 or not np.isfinite(prior).all() or (prior < 0).any() or (prior > 1).any():
        raise ValueError('Invalid global calibration blend')
    if (prior.ndim == 2 and (prior.shape != (4,3) or not np.allclose(prior.sum(1),1)
                             or (np.diff(prior[:,1:],axis=0)<-1e-9).any())
            or prior.ndim == 1 and (prior.shape != (4,) or (np.diff(prior)<-1e-9).any())
            or prior.ndim not in (1,2)):
        raise ValueError('The calibration prior must be cumulative across horizons')
    if p.shape[1:] != prior.shape:
        raise ValueError('Wrong probability dimensions')
    return (1-weight)*p + weight*prior
