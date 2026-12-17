"""Recover verified historical OOF scores, fit ONE fixed calibration, diagnose later data.

Never retrains trees or changes old artifacts. The later period was already
inspected: it is an out-of-fit post-hoc diagnostic, NOT a blind final test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from run import HERE, BASE, sha
from progress import Progress, atomic_json
from fit_first_common import group_splits
from replay_improvements import legacy_projection, aligned, verify_hashes
from probability_calibration import fit_calibration
from demand_refinement_metrics import (KEYS, PROBABILITIES, validate_predictions,
    ranking_at_fraction, labelled_score, group_diagnostics)


def physical_keys(row):
    event, ticket = str(row.event_id), str(row.ticket_id)
    values={ticket if '|ticket:' in ticket or '|created:' in ticket else event+'|ticket:'+ticket}
    created=str(getattr(row,'created_at_unix','')).removesuffix('.0')
    if created and created not in {'nan','None','NaT'}:
        values.add(event+'|created:'+created)
    return values


def excluded_calibration_groups(history, context):
    """Exclude shared identity/text groups using FEATURES ONLY, never outcomes."""
    physical=set().union(*(physical_keys(row) for row in context.itertuples(index=False)))
    normalize=lambda values: values.fillna('').astype(str).str.replace(r'\s+','',regex=True).str.lower()
    texts=set(normalize(context.raw_description)) - {''}
    shared_physical=np.array([bool(physical_keys(row)&physical) for row in history.itertuples(index=False)])
    shared_text=normalize(history.raw_description).isin(texts).to_numpy()
    return set(history.loc[shared_physical|shared_text,'duplicate_group'])


def recover_raw_oof(frame, payload, model_dir, progress):
    from modeling import aligned_probabilities
    if any(float(t)!=1. for t in payload['temperatures'].values()):
        raise ValueError('Historical raw reconstruction requires the identity-calibrated fit-first model')
    parts=[]
    guards={}
    for h in sorted(map(int,payload['selected_features'])):
        target=f'state_{h}d'
        part=frame[frame[target].ge(0)].reset_index(drop=True)
        selected=payload['selected_features'][str(h)]
        names=selected['numeric']+selected['categorical']
        for fold,ti,vi in group_splits(part,target,(0,1,2)):
            progress.phase(f'historical OOF reconstruction: {h}d fold {fold}',len(vi))
            path=model_dir/f'crossfit_{h}d_{fold}.joblib'
            marker=path.with_suffix('.sha256')
            if not path.is_file() or not marker.is_file() or sha(path)!=marker.read_text().strip():
                raise ValueError('Historical group checkpoint hash mismatch: '+str(path))
            guards[str(path)]=sha(path);guards[str(marker)]=sha(marker)
            cache=joblib.load(path)
            if cache.get('fingerprint')!=payload['training_frame_fingerprint']:
                raise ValueError('Historical checkpoint/feature-frame mismatch')
            train_groups=set(part.iloc[ti].duplicate_group)
            if train_groups & set(part.iloc[vi].duplicate_group):
                raise ValueError('OOF group leakage')
            out=part.iloc[vi][['ticket_id','event_id','landmark_at','price','duplicate_group']].copy()
            out['fold']=fold;out['horizon_days']=h
            out['true_state']=part.iloc[vi][target].to_numpy(int)
            out['prediction_basis']='reconstructed_group_crossfit'
            out[PROBABILITIES]=aligned_probabilities(cache['model'],part.iloc[vi][names])
            parts.append(out)
            progress.update(len(vi),force=True)
    return pd.concat(parts,ignore_index=True),guards


def verify_legacy_reconstruction(raw, saved):
    old, recovered=aligned(saved),aligned(legacy_projection(raw))
    if not old.index.equals(recovered.index):
        raise ValueError('Historical OOF population differs')
    for col in ['true_state','fold']:
        if not np.array_equal(old[col].to_numpy(),recovered[col].to_numpy()):
            raise ValueError('Historical OOF folds/labels differ')
    delta=float(np.abs(old[PROBABILITIES].to_numpy()-recovered[PROBABILITIES].to_numpy()).max())
    if delta>1e-10:
        raise ValueError('Historical raw scores do not reconstruct the saved OOF: '+str(delta))
    return delta


def apply_bundle_frame(raw, bundle):
    from modeling import enforce_monotonic_horizons
    from calibration_bundle import apply_horizon
    expected=set(map(int,bundle['horizons']))
    sets=raw.groupby(['ticket_id','landmark_at']).horizon_days.agg(set)
    if not sets.map(lambda value:value==expected).all():
        raise ValueError('Joint calibration requires every trained horizon before selecting output horizons')
    result=raw.copy()
    for h,parameters in bundle['horizons'].items():
        mask=result.horizon_days.eq(int(h))
        result.loc[mask,PROBABILITIES]=apply_horizon(result.loc[mask,PROBABILITIES].to_numpy(float),parameters)
    return enforce_monotonic_horizons(result)


def fit_bundle(raw, cutoff, model_path, excluded, future_start, minimum_groups=40):
    from calibration_bundle import SCHEMA
    from probability_paths import PROJECTION_VERSION
    if pd.Timestamp(cutoff)>=pd.Timestamp(future_start):
        raise ValueError('Historical calibration cutoff overlaps later diagnostic input')
    fit=raw[~raw.duplicate_group.isin(excluded)].copy()
    parameters,details,priors={},{},{}
    for h,part in fit.groupby('horizon_days'):
        end=part.landmark_at+pd.Timedelta(days=int(h))
        if end.max()>pd.Timestamp(cutoff):
            raise ValueError('Immature calibration labels')
        counts=part.drop_duplicates(['duplicate_group','true_state']).groupby('true_state').size()
        if any(counts.get(c,0)<minimum_groups for c in range(3)):
            raise ValueError(f'{h}d: fewer than {minimum_groups} independent calibration groups per class: {counts.to_dict()}')
        historical=raw[raw.horizon_days.eq(h)]
        weights,prior=historical_prior_weights(historical,part)
        parameters[str(h)]=fit_calibration(part.true_state.to_numpy(int),
            part[PROBABILITIES].to_numpy(float),regularization=.01,sample_weight=weights)
        priors[str(h)]=prior
        details[str(h)]={'rows':len(part),'groups':part.duplicate_group.nunique(),
            'unique_groups_by_class':{str(c):int(counts.get(c,0)) for c in range(3)},
            'label_window_end_max':str(end.max()),
            'weighting':'inverse group repetition, then restore pre-exclusion historical natural class frequencies',
            'pre_exclusion_natural_class_rates':prior,
            'weighted_calibration_class_rates':[(weights*part.true_state.eq(c).to_numpy(float)).sum()/weights.sum() for c in range(3)],
            'past_only_constant_prior':priors[str(h)]}
    if set(parameters)!=set(map(str,sorted(raw.horizon_days.unique()))):
        raise ValueError('Calibration horizons are incomplete')
    bundle={'schema':SCHEMA,'status':'diagnostic_not_promoted','base_model_sha256':sha(model_path),
        'projection_version':PROJECTION_VERSION,'application_order':'base_temperature_then_bias_then_joint_projection',
        'calibration_cutoff':str(cutoff),'method':'fixed_group_weighted_historical_prior_preserved_class_bias_v2',
        'regularization_fixed_before_later_scoring':.01,'horizons':parameters,
        'excluded_shared_identity_text_groups':len(excluded),
        'future_test_labels_used_for_fitting_or_selection':False,
        'limitations':['Historical group-crossfit probabilities differ from full-fit deployment scores.',
            'Later period has already been inspected; this is not blind independent final testing.']}
    return bundle,details,priors


def historical_prior_weights(historical, retained):
    """Never let leakage exclusions/repeated-group weights rebalance classes.

    Restoration targets only the original PRE-EVALUATION historical rates,
    not a 50/50 distribution or later outcome prevalence. Base inverse-group
    weights reduce repeated-listing influence within each class.
    """
    if historical.empty or retained.empty:
        raise ValueError('Historical prior restoration requires calibration data')
    prior=np.array([historical.true_state.eq(c).mean() for c in range(3)])
    base=1/retained.duplicate_group.map(retained.groupby('duplicate_group').size()).to_numpy(float)
    weights=base.copy()
    for c in range(3):
        mask=retained.true_state.eq(c).to_numpy()
        if not mask.any() or prior[c]<=0:
            raise ValueError('Historical prior restoration requires all classes')
        weights[mask]*=prior[c]/base[mask].sum()
    rates=np.array([(weights*retained.true_state.eq(c).to_numpy()).sum()/weights.sum() for c in range(3)])
    if not np.allclose(rates,prior,atol=1e-12,rtol=0):
        raise ValueError('Natural historical class proportions were not preserved')
    return weights,prior.tolist()


def execute(folder, diagnostic, context_path):
    sys.path.insert(0,str(BASE/'demand_state_model'))
    from modeling import enforce_monotonic_horizons
    from probability_paths import PROJECTION_VERSION
    progress=Progress(folder/'worker.progress.json')
    manifest=json.loads((diagnostic/'manifest.json').read_text())
    model_dir=Path(manifest['model_root'])/'demand_state_model'
    model_path=model_dir/'demand_state.joblib'
    payload=joblib.load(model_path)
    state=json.loads((Path(manifest['model_root']).parent/'training_state.json').read_text())
    observed=Path(state['observed_dir'])/'demand_observed.joblib'
    meta_path=observed.with_suffix('.manifest.json')
    meta=json.loads(meta_path.read_text())
    guards={**manifest['model_hashes'],str(context_path):sha(context_path),
        str(observed):meta['frame_sha256'],str(meta_path):sha(meta_path),
        str(diagnostic/'demand_raw.csv'):sha(diagnostic/'demand_raw.csv'),
        str(model_dir/'oof_predictions.csv'):state['stages']['demand']['outputs'][str(model_dir/'oof_predictions.csv')]}
    verify_hashes(guards)
    fingerprint=hashlib.sha256(meta_path.read_bytes()+observed.read_bytes()).hexdigest()
    if fingerprint!=payload['training_frame_fingerprint']:
        raise ValueError('Historical observed frame is not the fitted model input')
    history=joblib.load(observed);history.attrs={}
    context=joblib.load(context_path);context.attrs={}
    features_only=context[['ticket_id','event_id','created_at_unix','raw_description','landmark_at']]
    excluded=excluded_calibration_groups(history,features_only)
    progress.phase('recover historical OOF probabilities; no tree training')
    raw,checkpoint_guards=recover_raw_oof(history,payload,model_dir,progress)
    guards.update(checkpoint_guards)
    delta=verify_legacy_reconstruction(raw,pd.read_csv(model_dir/'oof_predictions.csv',parse_dates=['landmark_at']))
    raw.to_csv(folder/'historical_raw_oof.csv',index=False)
    # This fixed protocol has ONE candidate and no tuning/threshold selection.
    # Parameters are saved before later outcome labels are read for scoring.
    progress.phase('fit fixed calibration from historical group-excluded scores')
    bundle,details,priors=fit_bundle(raw,payload['observation_cutoff'],model_path,excluded,features_only.landmark_at.min())
    atomic_json(folder/'calibration_candidate.json',bundle)
    progress.phase('later out-of-fit diagnostic; not blind future testing')
    future=pd.read_csv(diagnostic/'demand_raw.csv',parse_dates=['landmark_at'])
    original=enforce_monotonic_horizons(future)
    candidate=apply_bundle_frame(future,bundle)
    validate_predictions(original);validate_predictions(candidate)
    if not future.horizon_complete.eq(True).all():
        raise ValueError('The later diagnostic horizons must be mature')
    candidate.to_csv(folder/'candidate_predictions.csv',index=False)
    original.to_csv(folder/'original_predictions.csv',index=False)
    # Exercise the real, explicit inference adapter, independently of saved
    # raw prediction replay. It must agree on every ticket/horizon and must
    # not enable the candidate through default production configuration.
    progress.phase('real inference adapter parity; explicit diagnostic bundle')
    import data_loader
    from inference import predict
    from calibration_bundle import load_bundle
    baseline=Path(manifest['baseline_run'])
    baseline_meta=json.loads((baseline/'manifest.json').read_text())
    data_loader.MANUAL_DIR=baseline/'manual_masters'
    data_loader.FAIR_PRICE_CACHE=Path(baseline_meta['pairs'][0])/'fair_prices.csv'
    wide=predict(baseline/'inputs/0',future.landmark_at.min(),folder/'calibration_candidate.json',True).set_index('ticket_id')
    parity_error=0.
    for h,part in candidate.groupby('horizon_days'):
        part=part.set_index('ticket_id')
        if set(part.index)!=set(wide.index):
            raise ValueError('Inference adapter changed the evaluation population')
        names=[f'p_{state}_{int(h)}d' for state in ['active','sold','deleted']]
        parity_error=max(parity_error,float(np.abs(wide.loc[part.index,names].to_numpy()-part[PROBABILITIES].to_numpy()).max()))
    if parity_error>1e-10:
        raise ValueError('Real inference adapter differs from calibrated replay')
    parity={'status':'passed','rows':len(wide),'max_probability_error':parity_error,
            'candidate_explicitly_enabled':True,'production_defaults_changed':False}
    atomic_json(folder/'inference_parity.json',parity)
    constant=future.copy()
    for h,prior in priors.items():
        constant.loc[constant.horizon_days.eq(int(h)),PROBABILITIES]=prior
    constant=enforce_monotonic_horizons(constant)
    report={'status':'completed','base_model_training_executed':False,'calibration_fit_executed':True,
        'evaluation_purpose':'historical_oof_fit_then_later_posthoc_diagnostic_not_blind_test',
        'projection_version':PROJECTION_VERSION,'model_promotion':'none',
        'real_inference_parity':parity,
        'historical_legacy_reconstruction_max_error':delta,'calibration_horizons':details,'horizons':{}}
    for h in sorted(future.horizon_days.unique()):
        a=original[original.horizon_days.eq(h)];b=candidate[candidate.horizon_days.eq(h)]
        c=constant[constant.horizon_days.eq(h)]
        report['horizons'][str(h)]={'prediction_rows':len(a),'labelled_rows':int(a.true_state.ge(0).sum()),
            'original':labelled_score(a),'candidate':labelled_score(b),'past_only_constant':labelled_score(c),
            'original_ranking':{str(q):ranking_at_fraction(a,q) for q in [.05,.1,.2]},
            'candidate_ranking':{str(q):ranking_at_fraction(b,q) for q in [.05,.1,.2]},
            'original_weakness_groups':group_diagnostics(a,context),
            'candidate_weakness_groups':group_diagnostics(b,context)}
    progress.phase('validate final probability paths and source integrity')
    for col in ['p_sold','p_deleted']:
        wide=candidate.pivot(index=['ticket_id','landmark_at'],columns='horizon_days',values=col).sort_index(axis=1)
        if (np.diff(wide.to_numpy(),axis=1)<-1e-10).any():
            raise ValueError('Calibration broke cumulative risk monotonicity')
    report['monotonicity_violations']=0
    report['candidate_selection_on_later_labels']=False
    report['remaining_limitations']=['No untouched final-test date; no automatic adoption.',
        'All metrics exclude unknown outcomes, while top-k selection uses all listings.',
        'No claim of realized purchase profit or alternative-label evidence recovery.']
    verify_hashes(guards)
    atomic_json(folder/'refinement_report.json',report)
    atomic_json(folder/'worker_guards.json',guards)
    progress.finish()
    print(json.dumps({'status':'completed','report':str(folder/'refinement_report.json'),
                     'base_model_training_executed':False,'calibration_fit_executed':True},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--diagnostic',type=Path,required=True)
    parser.add_argument('--context',type=Path,required=True)
    args=parser.parse_args()
    execute(args.output,args.diagnostic,args.context)
