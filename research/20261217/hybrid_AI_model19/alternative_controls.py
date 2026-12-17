"""Align the same-performance alternative candidate against locked controls, without outcomes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from adoption_gate import check_paths
from alternative_candidate import REQUIRED_CONDITIONS, source_features, predict
from endpoint_labels import WINDOWS, canonical_frame, identity_map, load_raw, proof
from evaluation_overlap import jst, mask_learning_overlap
from fit_alternative_candidate import KEYS, read, verify_clock
from holdout_endpoint_audit import fresh_active
from origin_cohort import align, validate
from registration import HERE, PROTOCOL, read_registration, sha

BASE='archived_independent_recipe'
PRIOR='fixed_training_prior'
NO_PRICE='matching_candidate_without_price'
INDEX=KEYS+['horizon_days']


def pair(candidate, archived, prior, *, no_upstream_price, slot):
    if not no_upstream_price:
        raise ValueError('Provide a separately trained time-safe no-price candidate for any price-linked recipe')
    validate(candidate,INDEX)
    if not 1<=slot<=5 or not pd.api.types.is_bool_dtype(candidate.served) or candidate.served.isna().any():
        raise ValueError('Expect one complete source cohort and explicit served flags')
    check_paths(candidate.assign(slot=slot),['candidate'],2,allow_prefix=True)
    sites=candidate[KEYS].drop_duplicates()
    rows=align(sites,archived,['p_alternative'],horizons=True)
    f=candidate.merge(rows,on=INDEX,how='outer',validate='one_to_one',indicator=True)
    if not f._merge.eq('both').all():
        raise ValueError('Every source row needs all four candidate forecast keys')
    p=None if prior is None else np.asarray(prior,dtype=float)
    if p is None and f.served.any():
        raise ValueError('No fixed prior fit on confirmed same-performance training outcomes')
    if p is not None and (p.shape!=(len(WINDOWS),) or not np.isfinite(p).all() or
                          (p<0).any() or (p>1).any() or (np.diff(p)<-1e-9).any()):
        raise ValueError('The frozen training prior must be a cumulative probability path')
    valid_old=f.p_alternative.notna()
    old_check=f.assign(slot=slot,served=valid_old)
    check_paths(old_check,['p_alternative'],2,allow_prefix=True)
    f[BASE]=f.pop('p_alternative')
    f[NO_PRICE]=f.candidate.copy()
    f[PRIOR]=np.nan if p is None else f.horizon_days.map(dict(zip(WINDOWS,p)))
    f['abstain_reason']=f.abstain_reason.mask(f.served&~valid_old,'archived_control_unavailable')
    f['served']&=valid_old
    f['slot']=slot
    check_paths(f,['candidate',BASE,NO_PRICE,PRIOR],2,allow_prefix=True)
    return f[['slot',*INDEX,'served','abstain_reason','candidate',BASE,PRIOR,NO_PRICE]]


def load_archived(scope, baseline_scope, source_hash, origin, locked):
    proof=read(scope/'alternative_origin_report.json')
    spec=read(scope/'scope.json')
    path=scope/'alternative_origin_predictions.joblib'
    roster_path=baseline_scope/'identities.joblib'
    roster=read(baseline_scope/'report.json')
    if (proof['status']!='forecast_before_outcomes_matured'
            or proof['model_sha256']!=locked['baseline_sha256']['alternative_comparators']
            or roster['model_sha256']!=proof['model_sha256']
            or roster['index_sha256']!=sha(roster_path)
            or roster['member']!=BASE or roster['protocol_sha256']!=locked['protocol_sha256']
            or roster['status']!='development_scope_reproduced'
            or jst(roster['development_data_through_jst'])>=jst(origin)
            or spec.get('status')!='source_only' or spec.get('target') is not None
            or spec['contract']['source']!=source_hash
            or proof['scope_sha256']!=sha(scope/'scope.json')
            or proof['observed_outcome_files_read']!=0
            or pd.Timestamp(proof['origin_jst'])!=origin
            or proof['predictions_sha256']!=sha(path)):
        raise ValueError('Archived alternative comparator is not bound to this source')
    result=joblib.load(path).query("recipe=='independent'")
    if not result.landmark_at.eq(origin).all():
        raise ValueError('Archived comparison rows are from another origin')
    return result,joblib.load(roster_path),proof['predictions_sha256']


def load_candidate(folder, features, origin):
    report=read(folder/'report.json')
    weight=folder/'alternative_candidate.joblib'
    prior_path=folder/'alternative_training_prior.json'
    if (not report.get('training_performed') or sha(weight)!=report['weight_sha256']
            or sha(prior_path)!=report['prior_sha256'] or report['protocol_sha256']!=sha(PROTOCOL)
            or any(sha(HERE/name)!=digest for name,digest in report['code_sha256'].items())):
        raise ValueError('No verified trained same-performance candidate and fixed prior')
    if jst(report['development_through_jst'])>=jst(origin):
        raise ValueError('Candidate must predate the origin')
    prior=read(prior_path)
    if (tuple(prior['horizons'])!=WINDOWS or prior['schema']!='same_performance_training_prevalence_v1'
            or prior['protocol_sha256']!=report['protocol_sha256']
            or prior['development_through_jst']!=report['development_through_jst']):
        raise ValueError('Unverified same-performance prior')
    entry=report['development_overlap']['candidate']
    receipt=read(folder/entry['receipt'])
    index=folder/entry['registry']
    if (receipt['status']!='development_scope_reproduced' or receipt['task']!='alternative'
            or receipt['member']!='candidate' or receipt['protocol_sha256']!=report['protocol_sha256']
            or receipt['development_data_through_jst']!=report['development_through_jst']
            or receipt['model_sha256']!=report['weight_sha256'] or receipt['index_sha256']!=sha(index)):
        raise ValueError('Alternative candidate roster does not match the candidate')
    return predict(joblib.load(weight),features),prior['probabilities'],joblib.load(index)


def check_origin(source, old_scope, old_roster, output, slot, candidate_folder=None):
    if output.exists():
        raise FileExistsError(output)
    locked=read_registration()['inputs']
    source_manifest,source_hash,_=proof(source)
    raw=load_raw(source)
    origin=verify_clock(raw)
    ids=identity_map([raw])
    universe=canonical_frame(raw,ids)
    features=source_features(universe,origin)
    archived,roster,control_hash=load_archived(old_scope,old_roster,source_hash,origin,locked)
    natural_rows=features[KEYS+['days_to_show','abstain_reason']].merge(
        pd.DataFrame({'horizon_days':WINDOWS}),how='cross')
    source_ready=natural_rows.abstain_reason.eq('')&natural_rows.days_to_show.gt(natural_rows.horizon_days)
    if candidate_folder is not None:
        base,prior,index=load_candidate(candidate_folder,features,origin)
    else:
        base=natural_rows[INDEX+['abstain_reason']].assign(served=False,candidate=np.nan)
        base.loc[base.abstain_reason.eq('')&~source_ready,'abstain_reason']='performance_not_after_horizon'
        base.loc[source_ready,'abstain_reason']='same_performance_candidate_untrained'
        prior,index=None,None
    aligned=pair(base,archived,prior,no_upstream_price=True,slot=slot)
    active=fresh_active(universe,origin)
    overlap,overlap_details=mask_learning_overlap(active,ids,ids,{'alternative':[roster]+([index] if index else [])})
    cohort=aligned.merge(natural_rows[INDEX].assign(source_ready=source_ready),on=INDEX,validate='one_to_one')
    cohort=cohort.merge(overlap,on=KEYS,validate='many_to_one')
    if len(cohort)!=len(aligned):
        raise ValueError('The comparison changed the natural source denominator')
    cohort['abstain_reason']=cohort.abstain_reason.mask(cohort.served&cohort.alternative,
                                                      'known_alternative_development_id_or_text')
    cohort['served']&=~cohort.alternative
    report={str(h):dict(natural_rows=len(part),source_conditions_confirmed=int(part.source_ready.sum()),
                legacy_available=int(part[BASE].notna().sum()),
                source_confirmed_with_legacy=int((part.source_ready&part[BASE].notna()).sum()),
                those_free_of_detected_development_overlap=int(
                    (part.source_ready&part[BASE].notna()&~part.alternative).sum()),
                joint_prediction_rows=int(part.served.sum())) for h,part in cohort.groupby('horizon_days')}
    known=features[[f'{x}_known' for x in (*REQUIRED_CONDITIONS,'public_ask')]]
    missing=~known
    available=features.abstain_reason.ne('content_not_known_by_origin')
    source_diagnostic={'condition_not_established':{c.removesuffix('_known'):int(
                            (available&missing[c]).sum()) for c in known},
                       'only_this_condition_unestablished':{c.removesuffix('_known'):int(
                            (available&missing[c]&missing.sum(axis=1).eq(1)).sum()) for c in known},
                       'source_abstention_reasons':{str(k):int(n) for k,n in features.loc[
                           features.abstain_reason.ne(''),'abstain_reason'].value_counts().items()},
                       'late_content_excluded_from_condition_counts':int((~available).sum())}
    if sha(source_manifest)!=source_hash:
        raise ValueError('Verified source changed during comparison')
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m19_alt_pair_',dir=output.parent) as tmp:
        stage=Path(tmp)/'result'
        stage.mkdir()
        out=stage/'alternative.joblib'
        joblib.dump(cohort.drop(columns=['source_ready','alternative']),out,compress=3)
        result=dict(status='alternative_component_only_not_sealable',source_jst=str(origin),
                    source_evidence_sha256=source_hash,legacy_prediction_sha256=control_hash,
                    output_sha256=sha(out),horizons=report,overlap=overlap_details,
                    source_evidence_diagnostic=source_diagnostic,
                    same_performance_candidate_available=candidate_folder is not None,
                    fixed_same_performance_prior_available=prior is not None,
                    archived_target_is_different=True,outcomes_read=False,adoption_verified=False)
        (stage/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        stage.rename(output)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','old-scope','old-roster','output','candidate'):
        parser.add_argument('--'+key,type=Path,required=key!='candidate')
    parser.add_argument('--slot',type=int,default=1)
    args=parser.parse_args()
    print(json.dumps(check_origin(args.source.resolve(),args.old_scope.resolve(),args.old_roster.resolve(),
                                  args.output.resolve(),args.slot,args.candidate),indent=2))
