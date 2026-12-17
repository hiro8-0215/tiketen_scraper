"""Align demand comparisons without use of the future outcome frame."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from adoption_gate import check_paths
from origin_cohort import KEYS, HORIZONS, align
from registration import read, read_registration, sha

BASE='archived_multiclass_recipe'
NO_PRICE='matching_candidate_without_price'
PRIOR='fixed_training_prior'
PROBS=['p_active','p_sold','p_deleted']
UPSTREAM={'fair_price','price_gap_rate','price_gap_yen','fair_price_ratio',
          'market_reference_oof','ask_relative_to_oof'}


def pair(candidate, incumbent, prior, *, no_upstream_price):
    if not no_upstream_price:
        raise ValueError('A separate pinned no-price candidate is required for this feature recipe')
    if not candidate.slot.nunique()==1 or not pd.api.types.is_bool_dtype(candidate.served):
        raise ValueError('One source-time candidate cohort with boolean served flags is required')
    index=KEYS+['horizon_days']
    sites=candidate[KEYS].drop_duplicates()
    comparators=align(sites,incumbent,PROBS,horizons=True)
    f=candidate.merge(comparators,on=index,how='outer',indicator=True,validate='one_to_one')
    if not f._merge.eq('both').all():
        raise ValueError('The demand candidate must preserve all natural origin keys')
    p=np.asarray(prior,dtype=float)
    if p.shape!=(len(HORIZONS),3) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or (
            not np.allclose(p.sum(1),1) or (np.diff(p[:,1:],axis=0)<-1e-9).any()):
        raise ValueError('Fixed demand prior does not form a cumulative three-state path')
    provided=f[PROBS].notna().all(axis=1)
    needed=provided.groupby([f[k] for k in KEYS]).transform('all')
    before=f.served.copy()
    f['abstain_reason']=f.abstain_reason.mask(before&~needed,'archived_control_unavailable')
    f['served']=before&needed
    f[BASE]=list(f[PROBS].to_numpy())
    f[NO_PRICE]=f.candidate
    f[PRIOR]=[p[HORIZONS.index(h)] for h in f.horizon_days]
    cols=['slot',*index,'served','abstain_reason','candidate',BASE,NO_PRICE,PRIOR]
    f=f[cols].copy()
    check_paths(f,['candidate',BASE,NO_PRICE,PRIOR],3)
    return f,{'source_rows':len(sites),'prediction_keys':len(f),'candidate_served_at_1d':int(
              (before&f.horizon_days.eq(1)).sum()),'jointly_served_at_1d':int(
              (f.served&f.horizon_days.eq(1)).sum())}


def replay_smoke(candidate_dir,weights_dir,control_origin,scope,output):
    baseline=read_registration()['inputs']['baseline_sha256']['demand_comparators']
    pin=read(candidate_dir/'report.json')
    weight=weights_dir/'weights.joblib'
    proof=read(weights_dir/'report.json')
    old_pin=read(control_origin/'demand_origin_report.json')
    old=control_origin/'demand_origin_predictions.joblib'
    prior_path=scope/'demand_prior.json'
    prior=read(prior_path)
    prior_pin=read(scope/'fixed_training_prior/report.json')
    data=candidate_dir/'demand_candidate.joblib'
    if (pin['status']!='non_sealable_retrospective_smoke'
            or proof['weights_sha256']!=sha(weight) or pin['model_sha256']!=proof['weights_sha256']
            or pin['prediction_sha256']!=sha(data) or sha(old)!=old_pin['predictions_sha256']
            or sha(control_origin/'scope.json')!=old_pin['scope_sha256']
            or old_pin['observed_outcome_files_read']!=0 or old_pin['model_sha256']!=baseline
            or old_pin['origin_jst']!=pin['origin_jst']
            or prior_pin['model_sha256']!=sha(prior_path)
            or tuple(prior['horizons'])!=HORIZONS):
        raise ValueError('Dry run requires the originally stored cohort and comparators')
    bundle=joblib.load(weight)
    independent=not (set(bundle['feature_columns'])&UPSTREAM or
                      any('fair_price' in v or '_oof' in v for v in bundle['feature_columns']))
    old_rows=joblib.load(old).query("recipe=='multiclass'")
    _,stats=pair(joblib.load(data),old_rows,prior['probabilities'],no_upstream_price=independent)
    result={'status':'development_only_demand_comparison_alignment','origin_jst':pin['origin_jst'],
            **stats,'candidate_uses_upstream_price':False,'baseline_model_used':baseline,
            'outcomes_read':False,'adoption_verified':False}
    with output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return result


if __name__=='__main__':
    import sys
    from downstream import ROOT, VALIDATION
    sys.path[:0]=[str(ROOT/'decision_support_models/demand_state_model'),str(VALIDATION)]
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('candidate','weights','control-origin','control-scope','output'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(replay_smoke(a.candidate,a.weights,a.control_origin,a.control_scope,a.output),indent=2))
