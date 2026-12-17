"""Score the two existing price candidates on one explicit, used development pair.

Do not use this command for adoption. Predictions only use the dated source;
the endpoint later supplies outcomes and verified overlap exclusions. Outputs
are aggregate paired diagnostics, never row-level tickets or new weights.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from endpoint_labels import load_raw, outcome_tables, proof
from evaluation_overlap import jst, mask_for_score, mask_learning_overlap
from origin_cohort import KEYS, validate
from price_origin import forecast, fresh_active, match_reference_controls, matched_weights
from price_overlap import load_roster
from registration import PROTOCOL, read, sha
from remote_development_labels import assemble, local, pinned_endpoint, window
from snapshot_inputs import canonical_frame, identity_map


def paired_summary(predictions, outcomes, comparisons):
    validate(predictions,KEYS)
    validate(outcomes,KEYS)
    if not pd.api.types.is_bool_dtype(predictions.served) or predictions.served.isna().any():
        raise ValueError('Explicit boolean served flags are required')
    frame=predictions.merge(outcomes[KEYS+['outcome']],on=KEYS,how='outer',
                            validate='one_to_one',indicator=True)
    if not frame._merge.eq('both').all():
        raise ValueError('Use identical origin and outcome cohorts')
    y=frame.outcome.astype(float)
    if (y.notna()&(~np.isfinite(y)|y.le(0))).any():
        raise ValueError('An unconfirmed price must be null, not zero')
    methods=['candidate',*comparisons]
    hit=frame.served&y.notna()
    paired=frame.loc[hit]
    target=y.loc[hit]
    predictions=paired[methods].astype(float)
    if not np.isfinite(predictions).all().all() or predictions.le(0).any().any():
        raise ValueError('Paired rows need every declared model/baseline')
    error=predictions.sub(target,axis=0)
    abs_err=error.abs()
    response={'source_rows':len(frame),'candidate_served':int(frame.served.sum()),
              'confirmed_rows':int(y.notna().sum()),'scored_identical_rows':len(paired),
              'scored_events':int(paired.event_id.nunique()),
              'confirmed_but_abstained':int((y.notna()&~frame.served).sum())}
    def metrics(mask):
        if not mask.any():
            return {'rows':0,'methods':{}}
        return {'rows':int(mask.sum()),'methods':{key:{
            'mae_yen':float(abs_err.loc[mask,key].mean()),
            'mape_pct':float((abs_err.loc[mask,key]/target.loc[mask]).mean()*100),
            'bias_yen':float(error.loc[mask,key].mean()),
        } for key in methods}}
    lo,hi=read(PROTOCOL)['metrics']['reference_price']['price_slices_yen']
    response.update({'all':metrics(target.notna()),
        'price_slices':{'low':metrics(target.le(lo)),
                        'central':metrics(target.gt(lo)&target.lt(hi)),
                        'high':metrics(target.ge(hi))},
        'leave_one_event_out':{event:metrics(paired.event_id.ne(event))
                               for event in sorted(paired.event_id.unique())}})
    return response


def reference_compare(universe, identities, start, prediction, cache, expected):
    from price_legacy_baselines import frozen_controls, manual_controls, source_controls

    *_, trained, inputs, cutoffs=frozen_controls(include_registries=True)
    if any(jst(cutoff)>=jst(start) for cutoff in cutoffs.values()):
        raise ValueError('Both frozen reference controls must precede the source clock')
    manuals=manual_controls()
    source_files=[*inputs,*manuals.values(),cache]
    digests={str(p):sha(p) for p in source_files}
    if digests[str(cache)]!=expected:
        raise ValueError('Only the specific verified cache may be used')
    controls,availability=source_controls(universe,identities,start,cache,expected,manuals)
    combined=match_reference_controls(prediction,controls)
    if any(sha(Path(p))!=h for p,h in digests.items()):
        raise ValueError('Reference control inputs changed during source inference')
    return combined, list(trained.values()), {
        'source_input_sha256':digests,'training_cutoffs_jst':{k:jst(v).isoformat() for k,v in cutoffs.items()},
        'source_cache_sha256':expected,'source_availability':availability,'new_semantics_generated':False,
        'known_partial_cache':True}


def confirmed_description_scope(source_eligible, labels, source_controls_excluded):
    """Price outcomes choose offline work items only, never predictor inputs."""
    confirmed=labels.loc[labels.outcome.notna(),KEYS]
    eligible=source_eligible.merge(confirmed,on=KEYS,how='inner',validate='one_to_one')
    excluded=source_controls_excluded[KEYS+['reference_price_all_controls']]
    eligible=eligible.merge(excluded,on=KEYS,validate='one_to_one')
    return sorted(set(eligible.loc[~eligible.reference_price_all_controls,'raw_description']))


def fill_confirmed_semantics(folder, source_universe, source_ids, later_ids, source_rows, labels,
                             start, index, seed, seed_sha, origin_hash, endpoint_hash, batch):
    from price_legacy_baselines import frozen_controls, reference_cohort
    from holdout_semantic_scope import generate_price
    from progress import atomic_json

    cfg16,cfg18,identities,groups,control_rosters,_,cutoffs=frozen_controls(include_registries=True)
    if any(jst(cutoff)>=jst(start) for cutoff in cutoffs.values()):
        raise ValueError('Both frozen reference controls must precede the source clock')
    _,eligible,_=reference_cohort(source_universe,source_ids,start,(cfg16,cfg18,identities,groups))
    excluded,_=mask_learning_overlap(source_rows,source_ids,later_ids,{
        'reference_price_all_controls':[index['reference_price'],*control_rosters.values()]})
    descriptions=confirmed_description_scope(eligible,labels,excluded)
    if sha(seed)!=seed_sha or not descriptions:
        raise ValueError('No valid description scope or read-only seed')
    # This directory may contain descriptions from previously archived public
    # listings. Keep it local and separate from the production Qwen cache.
    scope={'status':'retroactive_confirmed_sale_description_probe_only','origin_evidence_sha256':origin_hash,
            'endpoint_development_receipt_sha256':endpoint_hash,'seed_sha256':seed_sha,
            'description_set_sha256':sha256(json.dumps(descriptions,ensure_ascii=True).encode()).hexdigest(),
            'description_count':len(descriptions),'eligibility_changes_not_allowed':True}
    folder=folder.resolve()
    scope_file=folder/'description_probe_scope.json'
    cache=folder/'price_semantic_features.json'
    if folder.exists():
        if not scope_file.exists() or read(scope_file)!=scope or not cache.exists():
            raise ValueError('The resumable diagnostic cache folder is for another immutable scope')
    else:
        folder.mkdir(parents=True,exist_ok=False)
        earlier=read(seed)
        atomic_json(cache,{d:earlier[d] for d in descriptions if d in earlier})
        atomic_json(scope_file,scope)
    before=read(cache)
    missing=sum(not bool(before.get(t,{}).get('semantic_available')) for t in descriptions)
    print(f'Retrospective text only: {len(descriptions)} required, {missing} to generate',flush=True)
    generate_price(folder,descriptions,batch)
    report=read(folder/'price_semantic_report.json')
    if report['status']!='completed' or sha(cache)!=report['sha256'] or sha(seed)!=seed_sha:
        raise ValueError('Semantic probe did not produce exact verified cache bytes')
    return cache,report['sha256'],{**scope,'missing_before_this_call':missing,
                                    'semantic_report_sha256':sha(folder/'price_semantic_report.json')}


def scoped_ablation_forecast(model_folder, historical_receipt, source_evidence, universe, start):
    from reference_feature_ablation import DESIGNS, VINTAGE, predict as predict_ablation, read_manual, source_features
    report=read(model_folder/'report.json')
    payload=model_folder/'last_development_fold_models.joblib'
    if (report['status']!='nonoverlapping_development_ablation_only'
            or report['manual_commit']!=VINTAGE or report['fixed_history_receipt_sha256']!=sha(historical_receipt)
            or sha(payload)!=report['model_sha256']):
        raise ValueError('Unverified ablation candidate and training archives')
    archives=read(historical_receipt)['contract']['inputs']
    if archives.get(str(source_evidence.resolve()))!=sha(source_evidence):
        raise ValueError('Ablation weights do not correspond to this historical source')
    fold=report['folds'][-1]
    if (pd.Timestamp(fold['origin_jst'])!=start or pd.Timestamp(fold['maximum_label_known_jst'])>=start):
        raise ValueError('Ablation comparison must match its separately purged historical fit')
    manual=read_manual()
    if report['manual_hashes']!=manual[2]:
        raise ValueError('Ablation input master does not match the prior archive')
    import joblib
    product=joblib.load(payload)
    if product['schemas']!=DESIGNS or pd.Timestamp(product['origin_jst'])!=start:
        raise ValueError('Incorrect saved ablation feature schema or origin')
    features=source_features(universe,start,manual)
    values=features[KEYS].assign(show_text_candidate=predict_ablation(
        product['models']['show_text'],features,DESIGNS['show_text']))
    return values,{'report_sha256':sha(model_folder/'report.json'),'model_sha256':report['model_sha256'],
                   'feature_schema':DESIGNS['show_text'],'training_labels_through_jst':fold['maximum_label_known_jst']}


def scoped_qwen_forecast(model_folder, basis_report, source_digest, endpoint_digest, universe, start, cache, cache_digest):
    import joblib
    from reference_feature_ablation import predict as predict_ablation, read_manual, source_features
    from reference_qwen_ablation import LATE_QWEN_COLUMNS, attach_encoded, extract_archive
    report_path=model_folder/'report.json'
    report=read(report_path)
    payload=model_folder/'late_development_qwen.joblib'
    fold=report['separate_late_description_only_diagnostic']
    training_end=pd.Timestamp(fold['maximum_training_label_known_jst'])
    if (fold['status']!='late_pair_evaluated_separately' or pd.Timestamp(fold['origin_jst'])!=start
            or not training_end<start or fold['basis_source_receipt_sha256']!=source_digest
            or report['fixed_terminal_receipt_sha256']!=endpoint_digest
            or report['archive_scope_sha256']!=sha(basis_report)
            or sha(payload)!=report['late_development_weights_sha256']):
        raise ValueError('Qwen weights do not match the exact past-only fit and development window')
    manual=read_manual()
    if manual[2]!=read(basis_report)['manual_hashes']:
        raise ValueError('Qwen development metadata changed')
    product=joblib.load(payload)
    if product['features']!=LATE_QWEN_COLUMNS or pd.Timestamp(product['origin_jst'])!=start:
        raise ValueError('Incorrect Qwen development feature schema or origin')
    features=source_features(universe,start,manual)
    archives=fold['supplement_cache']['archives']
    if len(archives)!=1 or archives[0]['sha256']!=cache_digest:
        raise ValueError('Use the same exact-description cache pinned to the late development comparison')
    encoded,_=extract_archive([cache],[cache_digest],features.raw_description)
    available=attach_encoded(features,encoded).loc[lambda f:f.qwen_ready]
    values=available[KEYS].copy()
    values['show_qwen_candidate']=(predict_ablation(product['model'],available,LATE_QWEN_COLUMNS)
                                   if len(available) else np.array([],dtype=float))
    return values,{'report_sha256':sha(report_path),'model_sha256':report['late_development_weights_sha256'],
                   'feature_schema':LATE_QWEN_COLUMNS,'training_labels_through_jst':str(training_end),
                   'scoring_cache_sha256':cache_digest,'outcome_scoped_cache_not_operating_coverage':True}


def run(source, previous_report, clone, ref, cond, roster, *, legacy_cache=None, cache_digest=None,
        confirmed_cache_dir=None, semantic_batch=8, ablation=None, historical_receipt=None, qwen_ablation=None):
    before=read(previous_report)
    if before.get('status')!='development_only_no_forecast_or_adoption' or before.get('unused_test_consumed') is not False:
        raise ValueError('Use a pre-existing designated development window, never a prospective receipt')
    manifest,digest,origin_commit=proof(source)
    if before['origin_commit']!=origin_commit or before['origin_receipt_sha256']!=digest:
        raise ValueError('Mismatched independently verified origin')
    initial=load_raw(source)
    start=initial.last_observed_at.max()
    w1,r1=matched_weights(ref,'candidates.joblib')
    w2,r2=matched_weights(cond,'candidate.joblib')
    weight_hashes={'reference_price':r1['outputs']['candidates.joblib'],
                   'conditional_sale_price':r2['outputs']['candidate.joblib']}
    index,stamp=load_roster(roster,expected_models=weight_hashes)
    development_cutoff=pd.Timestamp(stamp['training_cutoff_jst'])
    if pd.isna(development_cutoff) or development_cutoff>start:
        raise ValueError('Fit cutoff cannot be after the source clock')
    first_ids=identity_map([initial])
    source_universe=canonical_frame(initial,first_ids)
    candidate_ref,candidate_cond=forecast(source_universe,start,w1,w2)
    source_rows=fresh_active(source_universe,start)
    ablation_prediction=None
    if (ablation is None)!=(historical_receipt is None) or (ablation is not None and legacy_cache is None):
        raise ValueError('Ablation comparison requires both its archival receipt and frozen reference controls')
    if ablation is not None:
        ablation_prediction,ablation_proof=scoped_ablation_forecast(
            ablation,historical_receipt,manifest,source_universe,start)
    comparison=None
    if bool(legacy_cache)!=bool(cache_digest):
        raise ValueError('A reference cache and its verified digest are required together')
    if confirmed_cache_dir is not None and not (legacy_cache is not None and semantic_batch>=1):
        raise ValueError('A verified seed and positive batch are required to fill the offline probe cache')
    if legacy_cache is not None and confirmed_cache_dir is None:
        comparison, control_rosters, control_audit=reference_compare(
            source_universe,first_ids,start,candidate_ref,legacy_cache,cache_digest)
    qwen_values,qwen_proof=None,None
    if qwen_ablation is not None:
        if comparison is None or ablation is None:
            raise ValueError('Qwen comparison requires the verified cache, frozen controls and basis ablation')
        qwen_values,qwen_proof=scoped_qwen_forecast(
            qwen_ablation,ablation/'report.json',digest,sha(previous_report),source_universe,start,legacy_cache,cache_digest)

    entries,read_blob=pinned_endpoint(before['endpoint_commit'],clone)
    future,receipt=assemble(entries,read_blob)
    if before['endpoint_master_sha256']!=receipt['csv_hashes']:
        raise ValueError('Endpoint CSVs differ from the designated development audit')
    _,end=window(initial,future)
    if before['verified_through_jst']!=local(end).isoformat():
        raise ValueError('Unexpected endpoint clock')
    # Price targets in outcome_tables depend only on original/endpoint fields.
    # Do not use this call's demand tables: interval polls are not read here.
    labels,_,audit=outcome_tables(initial,future,[],start,end,1)
    if int(labels.outcome.notna().sum())!=before['development_confirmed_prices']:
        raise ValueError('Price label count differs from the prior independent reconstruction')
    later_ids=identity_map([initial,future])
    if confirmed_cache_dir is not None:
        generated,generated_digest,text_audit=fill_confirmed_semantics(
            confirmed_cache_dir,source_universe,first_ids,later_ids,source_rows,labels,start,index,
            legacy_cache,cache_digest,digest,sha(previous_report),semantic_batch)
        comparison,control_rosters,control_audit=reference_compare(
            source_universe,first_ids,start,candidate_ref,generated,generated_digest)
        control_audit['explicitly_retroactive_description_scope']=text_audit
        control_audit['new_semantics_generated']=text_audit['missing_before_this_call']>0
        control_audit['prediction_coverage_is_not_an_operating_metric']=True
    registries={name:[reg] for name,reg in index.items()}
    if comparison is not None:
        registries['reference_price_all_controls']=[index['reference_price'],*control_rosters]
    exclusions,overlap=mask_learning_overlap(source_rows,first_ids,later_ids,registries)
    result={}
    tasks=[
        ('reference_price',candidate_ref,['prior_event_median']),
        ('conditional_sale_price',candidate_cond,['retain_initial_ask']),
    ]
    if comparison is not None:
        comparators=['frozen_model16','frozen_model18','prior_event_median']
        if ablation_prediction is not None:
            comparison=comparison.merge(ablation_prediction,on=KEYS,how='left',validate='one_to_one')
            if (comparison.served&comparison.show_text_candidate.isna()).any():
                raise ValueError('Ablation did not preserve the shared scored source')
            comparators.append('show_text_candidate')
        tasks.append(('reference_price_all_controls',comparison,
                     comparators))
        if qwen_values is not None:
            qwen_paired=comparison.merge(qwen_values,on=KEYS,how='left',validate='one_to_one')
            qwen_paired.loc[qwen_paired.served&qwen_paired.show_qwen_candidate.isna(),'abstain_reason']='qwen_unavailable'
            qwen_paired['served']=qwen_paired.served&qwen_paired.show_qwen_candidate.notna()
            tasks.append(('reference_price_all_controls_with_qwen',qwen_paired,[*comparators,'show_qwen_candidate']))
    for target,predictions,comparisons in tasks:
        overlap_key='reference_price_all_controls' if target.endswith('_with_qwen') else target
        eligible,counts=mask_for_score(predictions,exclusions,overlap_key)
        result[target]={**counts,'paired':paired_summary(eligible,labels,comparisons)}
    if sha(manifest)!=digest:
        raise ValueError('Origin changed during the diagnostic')
    return {'status':'designated_development_price_diagnostic_only','origin_commit':origin_commit,
            'endpoint_commit':before['endpoint_commit'],'observed_origin_jst':local(start).isoformat(),
            'endpoint_jst':local(end).isoformat(),'fit_cutoff_jst':local(development_cutoff).isoformat(),
            'fit_cutoff_equals_origin':development_cutoff==start,'model_sha256':weight_hashes,
            'source_receipt_sha256':digest,'development_endpoint_receipt_sha256':sha(previous_report),
            'fit_roster_sha256':stamp['index_sha256'],'price_label_diagnostics':audit['price_unknown_by_reason'],
            'overlap':overlap,'results':result,
            'frozen_model16_and_18_not_scored': not (
                comparison is not None and result['reference_price_all_controls']['paired']['scored_identical_rows']>0),
            'frozen_reference_inputs':control_audit if comparison is not None else None,
            'show_text_ablation_development_weights':ablation_proof if ablation_prediction is not None else None,
            'show_qwen_ablation_development_weights':qwen_proof,
            'training_performed':False,'adoption_verified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','development-report','isolated-git','reference','conditional','fit-roster','output'):
        parser.add_argument('--'+arg,type=Path,required=arg!='isolated-git')
    parser.add_argument('--legacy-cache',type=Path)
    parser.add_argument('--legacy-cache-sha256')
    parser.add_argument('--confirmed-descriptions-cache-dir',type=Path,
                        help='Offline confirmed-sale score only; do not use the cohort to report operating coverage')
    parser.add_argument('--semantic-batch',type=int,default=8)
    parser.add_argument('--ablation',type=Path)
    parser.add_argument('--historical-receipt',type=Path)
    parser.add_argument('--qwen-ablation',type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    value=run(args.source,args.development_report,args.isolated_git,args.reference,args.conditional,args.fit_roster,
              legacy_cache=args.legacy_cache,cache_digest=args.legacy_cache_sha256,
              confirmed_cache_dir=args.confirmed_descriptions_cache_dir,semantic_batch=args.semantic_batch,
              ablation=args.ablation,historical_receipt=args.historical_receipt,qwen_ablation=args.qwen_ablation)
    with args.output.open('x',encoding='utf-8') as output:
        print(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),file=output)
    for task,diagnostic in value['results'].items():
        print(task,json.dumps(diagnostic['paired']['all'],ensure_ascii=False))
