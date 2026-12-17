"""Check two already-developed demand recipes on an explicit later development pair."""
import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import demand_current_ratios as ratios
from control_decision_overlap import registry
from demand_inference import overlap_from_canonical
from demand_snapshot_ablation import CURRENT_MARKET, current_only, load_development
from demand_snapshot_candidate import RECIPE, infer, rebuild_stock
from demand_source_pack import configure, source_frame_from_canonical
from downstream import HORIZONS, calibration, fit_one, forecast
from endpoint_labels import load_raw, local, outcome_tables, proof
from evaluation_overlap import mask_learning_overlap
from paired_outcomes import attach_outcomes
from registration import read, sha
from remote_development_labels import assemble, observation_records, pinned_endpoint, window
from runtime_guard import profile_training
from scale_compare import learn_weight, prior_for
from snapshot_inputs import canonical_frame, identity_map

KEYS=['event_id','ticket_id']


def verify_semantics(scope, origin_manifest, origin, schema):
    """Use only exact source text keys from an archive ending at this origin."""
    scope_path=scope/'scope.json'
    prior=read(scope_path)
    target=Path(prior['target'])/'snapshot_evidence.json'
    meta_path=scope/'decision_semantic_report.json'
    cache=scope/'decision_semantic_features.csv'
    meta=read(meta_path)
    digest=sha(cache)
    if (prior['status']!='scoped' or target.resolve()!=origin_manifest.resolve()
            or prior['contract']['manifests'].get(str(target))!=sha(origin_manifest)
            or pd.Timestamp(prior['end_jst'])!=origin
            or meta['schema_version']!=schema or meta['status']!='completed'
            or not meta['quality_gate_passed'] or meta['sha256']!=digest):
        raise ValueError('Semantic cache must be an intact, target-free archive ending exactly at this origin')
    return cache,{str(scope_path):sha(scope_path),str(meta_path):sha(meta_path),str(cache):digest}


def model(pack,n,c,train,cal,recipe,support,prior):
    fit=fit_one(train,'demand',n,c,4)
    weight,_=learn_weight([(cal,forecast(fit,cal))],prior,'demand')
    return {**fit,'recipe':recipe,'prior':prior,'prior_weight':weight,
            'training_support':support(train),'development_through_jst':str(pack['dev_end']),
            'protocol_sha256':pack['protocol']}


def scores(labels, predicted):
    y=labels.outcome.to_numpy(int)
    if not len(y):
        return {},{}
    p={key:np.stack(labels[key]) for key in predicted}
    if any(v.shape!=(len(y),3) or not np.isfinite(v).all() or (v<0).any()
           or not np.allclose(v.sum(1),1,atol=1e-8,rtol=0) for v in p.values()):
        raise ValueError('Every scored row needs a valid three-state probability')
    loss={key:-np.log(np.clip(v[np.arange(len(y)),y],1e-12,1)) for key,v in p.items()}
    result={k:{'log_loss':float(loss[k].mean()),
               'brier':float(np.square(np.eye(3)[y]-v).sum(1).mean()),
               'sold_ap':float(average_precision_score(y==1,v[:,1])) if np.unique(y==1).size==2 else None,
               'sold_calibration':calibration(y,v,1)} for k,v in p.items()}
    sensitivity={}
    for event in labels.event_id.unique() if {'absolute','normalized'}.issubset(p) else ():
        mask=labels.event_id.ne(event).to_numpy()
        if mask.any():
            sensitivity[str(event)]={'remaining':int(mask.sum()),'normalized_minus_absolute_log_loss':
                                     float((loss['normalized']-loss['absolute'])[mask].mean())}
    return result,sensitivity


def available_metrics(group, method):
    # The fixed prior is scored again on this exact coverage slice, never
    # compared across cohorts as if the forecast targets were identical.
    known=group.loc[group.outcome.ge(0)]
    fields,_=scores(known,(method,'prior'))
    return {'eligible_source_rows':len(group),'known':len(known),'unknown':len(group)-len(known),
            'classes':{str(k):int(known.outcome.eq(k).sum()) for k in range(3)},'metrics':fields}


def evaluate(natural,labels,exclusions,origin):
    x=attach_outcomes('demand',natural,labels,local(origin)).merge(
        exclusions,on=KEYS,how='left',validate='many_to_one')
    if x.demand.isna().any():
        raise ValueError('Missing source overlap flags')
    result={}
    for h,g in x.groupby('horizon_days'):
        known=g.outcome.ge(0)
        common=g.absolute_served&g.normalized_served
        paired=g.loc[known&common&~g.demand]
        no_overlap=g.loc[~g.demand]
        metrics,sensitivity=scores(paired,('absolute','normalized','prior'))
        result[str(h)]={'source_rows':len(g),'unknown':int((~known).sum()),
                        'absolute_served':int(g.absolute_served.sum()),'normalized_served':int(g.normalized_served.sum()),
                        'joint_served':int(common.sum()),'removed_known_overlap':int((known&common&g.demand).sum()),
                        'paired':len(paired),'paired_events':int(paired.event_id.nunique()),
                        'paired_classes':{str(k):int(paired.outcome.eq(k).sum()) for k in range(3)},
                        'paired_metrics':metrics,'leave_one_event_out':sensitivity,
                        'coverage_slices':{
                            'absolute_served':available_metrics(no_overlap.loc[no_overlap.absolute_served],'absolute'),
                            'normalized_served':available_metrics(no_overlap.loc[no_overlap.normalized_served],'normalized'),
                            'normalized_only':available_metrics(no_overlap.loc[
                                no_overlap.normalized_served&~no_overlap.absolute_served],'normalized')}}
    return result


def evaluate_price_bridge(natural,labels,exclusions,origin):
    x=attach_outcomes('demand',natural,labels,local(origin)).merge(
        exclusions,on=KEYS,how='left',validate='many_to_one')
    if x.demand.isna().any():
        raise ValueError('Missing scope for reference price bridge comparison')
    result={}
    for h,g in x.groupby('horizon_days'):
        sample=g.loc[g.outcome.ge(0)&g.served&~g.demand]
        metrics,_=scores(sample,('no_reference','median_reference','learned_reference','prior'))
        by_event={}
        for event in sample.event_id.unique():
            subset=sample.loc[sample.event_id.ne(event)]
            by_event[str(event)]={'rows':len(subset),'metrics':scores(
                subset,('no_reference','median_reference','learned_reference'))[0]}
        result[str(h)]={'paired_rows':len(sample),'paired_events':int(sample.event_id.nunique()),
                        'classes':{str(k):int(sample.outcome.eq(k).sum()) for k in range(3)},
                        'unknown_natural':int(g.outcome.lt(0).sum()),'natural_rows':len(g),
                        'metrics':metrics,'leave_one_event_out':by_event}
    return result


def run(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    checked=read(a.endpoint)
    manifest,source_digest,origin_commit=proof(a.source)
    if (checked['status']!='development_only_no_forecast_or_adoption'
            or checked['unused_test_consumed'] or checked['origin_receipt_sha256']!=source_digest
            or checked['origin_commit']!=origin_commit):
        raise ValueError('This command is restricted to an already-used development pair')
    endpoint_digest=sha(a.endpoint)
    pack=load_development(a.prepared,a.calibration,a.selection)
    configure()
    from config import SEMANTIC_SCHEMA_VERSION
    from train_decision_refresh import old_feature_schema
    from evidence_jsonl import read_records

    initial=load_raw(a.source)
    origin=initial.last_observed_at.max()
    if not pack['dev_start']<pack['dev_end']<=origin or local(origin).isoformat()!=checked['observed_origin_jst']:
        raise ValueError('Selection labels must be available by the later development origin')
    cache,guards=verify_semantics(a.semantics,manifest,origin,SEMANTIC_SCHEMA_VERSION)
    guards.update(pack['guards'])
    guards[str(manifest)]=source_digest
    guards[str(a.endpoint)]=endpoint_digest
    source_meta=read(manifest)
    polls=[]
    for path in sorted(a.source.glob('observation_*.jsonl')):
        expected=source_meta['evidence_hashes'][path.name]
        if sha(path)!=expected:
            raise ValueError(f'Changed source poll: {path.name}')
        guards[str(path)]=expected
        polls.extend(read_records(path))

    train,cal,dev=(pack[k] for k in ('train','cal','dev'))
    # Previous model selection is included in the exclusion scope too.
    fit_roster,_=registry(pd.concat([train,cal,dev],ignore_index=True),pack['mapping'])
    n,c=current_only(*old_feature_schema(joblib.load(pack['base']),'demand'))
    prior=prior_for(train,'demand')
    absolute=model(pack,n,c,train,cal,RECIPE,profile_training,prior)
    r_n=[k for k in n if k not in CURRENT_MARKET]+list(ratios.FIELDS)
    r_c=[k for k in c if k not in CURRENT_MARKET]
    normalized=model(pack,r_n,r_c,ratios.ratios(train),ratios.ratios(cal),ratios.RECIPE,ratios.profile_training,prior)
    ids=identity_map([initial])
    universe=canonical_frame(initial,ids)
    columns=list(dict.fromkeys(absolute['feature_columns']+normalized['feature_columns']))
    columns=[k for k in columns if k not in ratios.FIELDS]
    source=source_frame_from_canonical(universe,origin,cache,columns)
    known,_=overlap_from_canonical(source,origin,universe,ids,fit_roster)
    source,rebuilt=rebuild_stock(source,polls,origin)
    supplied={}
    for label,bundle,frame in (('absolute',absolute,source),('normalized',normalized,ratios.ratios(source))):
        supplied[label]=infer(frame,bundle,origin,polls,known)
    natural=pd.concat([source[KEYS].assign(slot=1,horizon_days=h,
        absolute=list(supplied['absolute'][0][:,j]), absolute_served=supplied['absolute'][1],
        normalized=list(supplied['normalized'][0][:,j]),normalized_served=supplied['normalized'][1],
        prior=[prior[j]]*len(source)) for j,h in enumerate(HORIZONS)],ignore_index=True)
    bridge_frame,bridge_report=None,None
    if a.price_bridge is not None:
        from demand_price_bridge_ablation import experiment, recover_history, verified_forecasts
        bridge,bridge_guards=verified_forecasts(a.price_bridge,manifest,origin)
        guards.update(bridge_guards)
        train_codes,recovery=recover_history(train,a.price_bridge,bridge.origin.unique())
        print(f'Historical source codes recovered: {recovery.get("saved_training_codes_recovered",len(train_codes)):,}',flush=True)
        upstream,bridge_served,bridge_report=experiment(pack,ratios.ratios(train_codes),ratios.ratios(cal),
            ratios.ratios(source),supplied['normalized'][1],bridge,model,r_n,r_c,prior,ratios.profile_training,ratios.RECIPE)
        bridge_report['training_source_identity']=recovery
        bridge_frame=pd.concat([source[KEYS].assign(slot=1,horizon_days=h,served=bridge_served,
            prior=[prior[j]]*len(source),**{k:list(p[:,j]) for k,p in upstream.items()})
            for j,h in enumerate(HORIZONS)],ignore_index=True)
    print(f'Forecasts ready for {len(source):,} source rows; now reading the pinned outcome archive',flush=True)

    entries,reader=pinned_endpoint(checked['endpoint_commit'],a.isolated_git)
    terminal,receipt=assemble(entries,reader)
    if receipt['csv_hashes']!=checked['endpoint_master_sha256'] or any(
            entries.get(k)!=v for k,v in checked['endpoint_observation_blob_sha1'].items()):
        raise ValueError('End snapshots or poll blobs differ from the verified pair')
    start,end=window(initial,terminal)
    if local(end).isoformat()!=checked['verified_through_jst']:
        raise ValueError('End clock differs from receipt')
    records=observation_records(sorted(checked['endpoint_observation_blob_sha1']),reader)
    _,labels,_=outcome_tables(initial,terminal,records,start,end,1)
    actual={str(h):dict(Counter(str(y) for y in g.outcome)) for h,g in labels.groupby('horizon_days')}
    if actual!=checked['demand_outcomes']:
        raise ValueError('Reconstructed outcome counts differ from the prior verified results')
    from endpoint_labels import fresh_active
    excludes,scope=mask_learning_overlap(fresh_active(universe,origin),ids,identity_map([initial,terminal]),
                                        {'demand':[fit_roster]})
    results=evaluate(natural,labels,excludes,origin)
    if any(sha(Path(path))!=digest for path,digest in guards.items()):
        raise ValueError('Source files changed during replay')
    result={'status':'later_already_used_demand_diagnostic_not_prospective',
            'origin_jst':local(origin).isoformat(),'end_jst':local(end).isoformat(),
            'training_through_jst':str(pack['cutoff']),'calibration_through_jst':str(pack['cal_end']),
            'previous_development_through_jst':str(pack['dev_end']),'train_rows':len(train),'calibration_rows':len(cal),
            'source_rows_with_recomputed_stock':rebuilt,'overlap':scope,'input_sha256':guards,
            'recipe_availability':{k:v[2] for k,v in supplied.items()},'horizons':results,
            'baseline':'training_only_state_prior','incumbent_not_scored':True,
            'upstream_price_forecast_used':bridge_frame is not None,'new_qwen_generated':False,'production_changed':False,
            'adoption_verified':False}
    if bridge_frame is not None:
        result['price_bridge_on_matched_rows']={**bridge_report,
            'horizons':evaluate_price_bridge(bridge_frame,labels,excludes,origin)}
    with a.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','semantics','endpoint','prepared','calibration','selection','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--isolated-git',type=Path)
    p.add_argument('--price-bridge',type=Path)
    args=p.parse_args()
    for key,value in vars(args).items():
        if value is not None:
            setattr(args,key,value.resolve())
    result=run(args)
    shown=result.get('price_bridge_on_matched_rows')
    if shown:
        for h,value in shown['horizons'].items():
            print(h,{'paired':value['paired_rows'],'bridge_log_loss':{k:v['log_loss'] for k,v in value['metrics'].items()}})
    for h,value in result['horizons'].items():
        print(h,{'paired':value['paired'],'absolute':value['absolute_served'],'normalized':value['normalized_served'],
                'log_loss':{k:v['log_loss'] for k,v in value['paired_metrics'].items()}})
