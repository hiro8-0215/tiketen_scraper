"""Past-only calibration and fixed-policy replay on a dated diagnostic cohort."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, average_precision_score

from probability_calibration import fit_calibration, apply_calibration
from progress import atomic_json
from stage_cache import file_hash


def run(training, review, output):
    base = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(base/'buy_timing_model'))
    from config import PROFILES
    from decision import apply_policy, regret, summarize
    from train_policy import _candidates
    from data_loader import load_oof
    old = training/'models/alternative_arrival_model'
    policy_path = training/'models/buy_timing_model/policy.json'
    state_path = training/'training_state.json'
    manifest_path = review/'manifest.json'
    oof_path = old/'oof_predictions.csv'
    demand_oof = training/'models/demand_state_model/oof_predictions.csv'
    model_path = old/'alternative_arrival.joblib'
    alt_paths = list(review.glob('*__*/alternative_all.csv'))
    if len(alt_paths) != 1:
        raise ValueError('Expected exactly one observed diagnostic cohort')
    buy_path = review/'buy_predictions.csv'
    guards = {p:file_hash(p) for p in [oof_path, policy_path, model_path, manifest_path,
                                       state_path, alt_paths[0], buy_path, demand_oof]}
    state = json.loads(state_path.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest['status'] != 'completed' or manifest['model_hashes'].get(str(model_path)) != guards[model_path]
            or state['stages']['alternative']['outputs'].get(str(oof_path)) != guards[oof_path]
            or state['stages']['demand']['outputs'].get(str(demand_oof)) != guards[demand_oof]
            or manifest['model_hashes'].get(str(policy_path)) != guards[policy_path]):
        raise ValueError('Diagnostic/model/checkpoint fingerprints do not match')
    cutoff = pd.Timestamp(manifest['training_cutoff'])
    oof = pd.read_csv(oof_path, parse_dates=['landmark_at'],dtype={'ticket_id':str})
    later = pd.read_csv(alt_paths[0], parse_dates=['landmark_at'],dtype={'ticket_id':str})
    buy = pd.read_csv(buy_path, parse_dates=['landmark_at'],dtype={'ticket_id':str})
    if (not oof.prediction_basis.eq('group_crossfit').all()
            or not later.landmark_at.gt(cutoff).all()):
        raise ValueError('Expected group-excluded OOF and strictly later origins')
    keys = ['ticket_id','event_id','landmark_at','horizon_days']
    if later.duplicated(keys).any() or buy.duplicated(keys+['profile']).any():
        raise ValueError('Duplicate prediction keys')
    candidate = later.copy()
    parameters, priors = {}, {}
    for h, part in oof.groupby('horizon_days'):
        past = part[part.landmark_at + pd.Timedelta(days=int(h)) <= cutoff]
        if past.true_alternative.value_counts().min() < 40 or past.true_alternative.nunique() != 2:
            raise ValueError(f'{h}d lacks both historical calibration outcomes')
        p = past.p_alternative.to_numpy(float)
        # Calibration is fitted to the saved cumulative OOF representation,
        # not raw tree predictions. Replay uses the same representation.
        params = fit_calibration(past.true_alternative, np.column_stack([1-p,p]))
        mask = candidate.horizon_days.eq(h)
        values = candidate.loc[mask,'p_alternative'].to_numpy(float)
        candidate.loc[mask,'p_alternative'] = apply_calibration(
            np.column_stack([1-values,values]),params)[:,1]
        parameters[str(h)] = params
        priors[str(h)] = float(past.true_alternative.mean())
    candidate = candidate.sort_values(keys)
    candidate['p_alternative'] = candidate.groupby(keys[:3]).p_alternative.cummax()
    joined = later.merge(candidate[keys+['p_alternative']],on=keys,
                         suffixes=('_base','_adjusted'),validate='one_to_one')
    scores = {}
    for h, part in joined.groupby('horizon_days'):
        labelled = part[part.horizon_complete & part.true_alternative.isin([0,1])]
        y = labelled.true_alternative
        item = {'rows':len(y),'positive':int(y.sum()),'negative':int(y.eq(0).sum()),
                'unknown_or_immature':len(part)-len(y)}
        if y.nunique() == 2:
            for name,p in [('base',labelled.p_alternative_base),
                           ('calibrated',labelled.p_alternative_adjusted),
                           ('past_prior',np.full(len(y),priors[str(h)]))]:
                item[name] = dict(log_loss=float(log_loss(y,p,labels=[0,1])),
                                  brier=float(brier_score_loss(y,p)),
                                  average_precision=float(average_precision_score(y,p)))
        else:
            item['status'] = 'insufficient_both_classes'
        scores[str(h)] = item
    policies = json.loads(policy_path.read_text(encoding='utf-8'))['profiles']
    historical_policy = load_oof(demand_oof, oof_path)
    scenarios = (0., .5, 1.)
    robust = {}
    for profile, costs in PROFILES.items():
        robust[profile] = {}
        for h, part in historical_policy.groupby('horizon_days'):
            past = part[part.landmark_at + pd.Timedelta(days=int(h)) <= cutoff]
            if past.empty:
                raise ValueError(f'No mature OOF policy inputs for {h}d')
            candidates = list(_candidates())
            losses = np.array([[regret(action, costs, s).mean() for s in scenarios]
                               for action in (apply_policy(past, p) for p in candidates)])
            # Prefer the smallest worst excess over the best fixed policy in
            # each predeclared scenario. The scenario is not a fitted success rate.
            worst_excess = (losses - losses.min(axis=0)).max(axis=1)
            robust[profile][str(h)] = candidates[int(worst_excess.argmin())]
    common = buy.merge(candidate[keys+['p_alternative']],on=keys,
                       suffixes=('','_adjusted'),validate='many_to_one')
    common = common[common.true_state.isin([0,1,2]) & common.true_alternative.isin([0,1])]
    policy_scores = {}
    for (profile,h), part in common.groupby(['profile','horizon_days']):
        adjusted = apply_policy(part.assign(p_alternative=part.p_alternative_adjusted),
                                policies[profile][str(h)])
        robust_action = apply_policy(part, robust[profile][str(h)])
        policy_scores.setdefault(profile,{})[str(h)] = {
            'actions_changed':int(adjusted.action.ne(part.action).sum()),
            'robust_actions_changed':int(robust_action.action.ne(part.action).sum()),
            'scenarios':{str(success): {
                'base':summarize(part,PROFILES[profile],success),
                'adjusted_alternative':summarize(adjusted,PROFILES[profile],success),
                'past_fitted_robust_policy':summarize(robust_action,PROFILES[profile],success),
                'always_wait':summarize(part.assign(action='wait'),PROFILES[profile],success),
                'always_buy':summarize(part.assign(action='buy_now'),PROFILES[profile],success),
            } for success in scenarios}}
    for p,d in guards.items():
        if file_hash(p) != d:
            raise ValueError('Diagnostic input changed: '+str(p))
    output.mkdir(parents=True, exist_ok=False)
    report = {'status':'diagnostic_not_promoted', 'model_sha256':guards[model_path],
              'past_fit_cutoff':str(cutoff),'evaluation_origins':list(map(str,later.landmark_at.unique())),
              'test_labels_used_to_fit':False,'real_purchases_observed':False,
              'scope':'Historical held-later cohort; diagnostic was previously inspected.',
              'alternative':scores,'policy':policy_scores}
    atomic_json(output/'calibration_candidate.json', {
        'status':'diagnostic_not_promoted','base_model_sha256':guards[model_path],
        'method':'temperature_bias_on_native_cumulative_probabilities_then_cummax',
        'parameters':parameters})
    atomic_json(output/'report.json',report)
    atomic_json(output/'policy_candidate.json',{
        'status':'diagnostic_not_promoted','profiles':robust,
        'cutoff':str(cutoff),'scenario_success_assumptions':list(scenarios),
        'selection':'minimax excess regret across fixed scenarios on mature historical group OOF'})
    candidate.to_csv(output/'alternative_predictions.csv',index=False)
    print(json.dumps({'alternative':scores,'balanced':{
        h:{s:{k:round(v['mean_regret_yen'],2) for k,v in values.items()}
           for s,values in part['scenarios'].items()}
        for h,part in policy_scores.get('balanced',{}).items()}},indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training','review','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    run(args.training.resolve(),args.review.resolve(),args.output.resolve())
