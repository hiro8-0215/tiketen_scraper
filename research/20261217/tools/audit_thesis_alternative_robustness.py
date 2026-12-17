"""Audit additional November evidence and bound losses without imputing unknown labels."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from audit_thesis_evaluation import DAYS, ROOT, check, read, sha
from audit_thesis_november import ARCHIVE, KEYS, hashes, load, matched

EARLIER = ('9385b7f4a2813c2d7aa6', '893f055ad1aad51b3423')
RECIPES = ('independent', 'pooled_shallow')
TARGET = 'true_alternative'


def probability(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError('Expected finite probabilities in [0, 1]')
    return values


def loss_delta_bounds(y, baseline, candidate):
    """Sharp rowwise Brier bounds without adding constraints across rows or horizons."""
    y, p, q = np.asarray(y), probability(baseline), probability(candidate)
    if y.ndim != 1 or y.shape != p.shape or y.shape != q.shape or not np.isin(y,[-1,0,1]).all() or not len(y):
        raise ValueError('Expected aligned nonempty binary-or-unknown outcomes')
    known = y >= 0
    d0, d1 = q**2-p**2, (1-q)**2-(1-p)**2
    observed = np.where(y[known] == 0, d0[known], d1[known])
    missing = np.column_stack([d0[~known], d1[~known]])
    return {'known_delta': float(observed.mean()) if len(observed) else None,
            'relaxed_all_row_min': float((observed.sum()+missing.min(axis=1).sum())/len(y)),
            'relaxed_all_row_max': float((observed.sum()+missing.max(axis=1).sum())/len(y))}


def evaluate(frame, stored, *, start, end):
    if set(frame.recipe) != set(RECIPES) or set(frame.horizon_days) != set(DAYS):
        raise ValueError('Unexpected saved recipe or horizon')
    data = []
    for h in DAYS:
        scope = frame.loc[frame.horizon_days.eq(h)]
        a,b = [scope.loc[scope.recipe.eq(k)].sort_values(KEYS).reset_index(drop=True) for k in RECIPES]
        matched(a,b,TARGET)
        y = a[TARGET].to_numpy(int)
        if not np.isin(y,[-1,0,1]).all() or not pd.api.types.is_bool_dtype(a.horizon_complete):
            raise ValueError('Unexpected outcome codes')
        if not a.horizon_complete.eq(end >= start+pd.Timedelta(days=h)).all():
            raise ValueError('Stored horizon complete flags do not match the snapshot clocks')
        if (a[TARGET].ge(0)&~a.horizon_complete).any():
            raise ValueError('Confirmed label outside the completed horizon')
        known = y>=0
        counts = {str(k): int((y==k).sum()) for k in (0,1)}
        point = {'horizon_days':h,'scoped_rows':len(a),'known':int(known.sum()),'negative':counts['0'],
                 'positive':counts['1'],'negative_events':int(a.loc[y==0,'event_id'].nunique()),
                 'unknown':int((~known).sum()),'clock_completed':bool(a.horizon_complete.all()),'scores':{}}
        probs = [probability(f.p_alternative) for f in (a,b)]
        for name, p in zip(RECIPES, probs):
            saved = stored[name][str(h)]
            if counts != saved['confirmed_counts'] or point['unknown'] != saved['unknown_rows']:
                raise ValueError(f'Disagreement with archived evidence for {h} / {name}')
            if all(counts.values()):
                ll = float(log_loss(y[known],p[known],labels=[0,1]))
                check(ll,saved['log_loss'],'alternative archive log loss')
                point['scores'][name] = {'log_loss':ll,'brier':float(np.mean((p[known]-y[known])**2)),
                                         'brier_absent_only':float(np.mean(p[y==0]**2))}
        if point['clock_completed'] and known.any():
            point['brier_sensitivity_not_ci'] = loss_delta_bounds(y,*probs)
        data.append(point)
    return data


def inspect(folder, checked_seal):
    scope, verify, forecast, report = paths = [folder/name for name in
        ('scope.json','holdout_verification.json','alternative_holdout_predictions.joblib','alternative_holdout_report.json')]
    sc, v, r = map(read,(scope,verify,report))
    start,end = [pd.Timestamp(sc[k]) for k in ('start_jst','end_jst')]
    if not start<end or any(pd.Timestamp(o[k])!=exp for o in (v,r) for k,exp in
                           (('origin_jst',start),('target_jst',end))):
        raise ValueError('Inconsistent archived evaluation window')
    observed_sha=sha(forecast)
    if observed_sha != v['input_hashes'][forecast.name] or observed_sha != r['predictions_sha256']:
        raise ValueError('Alternative prediction hash mismatch')
    table = joblib.load(forecast)
    if not pd.to_datetime(table.landmark_at).eq(start).all():
        raise ValueError('Forecast clock in data differs from archive')
    result = {'start_jst':str(start),'end_jst':str(end),
              'forecast_sealed_before_first_horizon_verified':checked_seal,
              'horizons':evaluate(table,v['alternative'],start=start,end=end)}
    return result, {p:sha(p) for p in paths}


def run(output):
    _,contract,original,_ = load()
    windows=[]
    model_hashes=set()
    for folder in [*(ARCHIVE.parent/name for name in EARLIER),ARCHIVE]:
        window,pins=inspect(folder,folder==ARCHIVE)
        windows.append(window)
        original.update(pins)
        model_hashes.add(read(folder/'alternative_holdout_report.json')['training_model_sha256'])
    if len(model_hashes)!=1 or len(next(iter(model_hashes)))!=64:
        raise ValueError('The archived windows must use the same frozen alternative weights')
    hashes(original)
    result={'schema':'thesis_alt_november_archive_robustness_v1','windows':windows,
            'logical_unknown_brier_bounds_not_population_estimates':True,
            'cross_window_rows_not_pooled':True,'selection_or_model_changed':False,
            'preexisting_replay_contract_gates':contract['gates'],
            'input_sha256':{str(p.relative_to(ROOT)):h for p,h in original.items()}}
    with output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    return result


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    for window in run(ap.parse_args().output)['windows']:
        print(window['start_jst'], 'verified seal:',window['forecast_sealed_before_first_horizon_verified'])
        for h in window['horizons']:
            print(h['horizon_days'], {k:h[k] for k in ('known','negative','negative_events','unknown','brier_sensitivity_not_ci') if k in h})
