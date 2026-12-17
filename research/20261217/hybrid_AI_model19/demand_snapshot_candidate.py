"""Verify a current-inventory-only demand candidate before any prospective use."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import demand_current_ratios as relative
from demand_inference import outcome_columns
from demand_inventory_evidence import GAP,complete_polls
from demand_snapshot_ablation import CURRENT_MARKET,current_only,load_development
from downstream import HORIZONS,WEIGHT_MIN_BYTES,fit_one,forecast,free_at
from market_scale import apply_mix
from registration import PROTOCOL,read,sha
from runtime_guard import TAIL_LIMIT,gate,profile_training
from scale_compare import learn_weight,prior_for

KEYS=['event_id','ticket_id']
RECIPE='current_snapshot_no_sales_history'


def matched_inventory(frame,records,origin):
    events=set(frame.event_id.astype(str))
    observed,conflicts,details=complete_polls(records,events,origin)
    failures=pd.Series('',index=frame.index,dtype=object)
    matches={}
    for event,rows in frame.groupby('event_id',sort=False):
        stamp=max(observed[str(event)],default=None)
        if stamp is None or origin-stamp>GAP:
            failures.loc[rows.index]='no_fresh_complete_inventory'
        elif any(v>=stamp for v in conflicts[str(event)]):
            failures.loc[rows.index]='conflicting_latest_inventory'
        else:
            site=observed[str(event)][stamp]
            if set(rows.ticket_id.astype(str))!=site:
                failures.loc[rows.index]='source_ids_do_not_equal_complete_inventory'
            else:
                matches[event]=site
    return failures,matches,details


def evidence_at_origin(frame,records,origin):
    """A stock count must agree with all original IDs in the last complete poll."""
    failures,matches,details=matched_inventory(frame,records,origin)
    for event,rows in frame.groupby('event_id',sort=False):
        if event in matches and not pd.to_numeric(rows.market_active_count,errors='coerce').eq(
                len(matches[event])).all():
            failures.loc[rows.index]='market_stock_count_differs_from_poll'
    return failures,details


def rebuild_stock(frame,records,origin):
    """Rebuild observable stock from the full origin ID set; omit unproven prices."""
    _,matches,_=matched_inventory(frame,records,origin)
    result=frame.copy()
    updated=0
    for event,rows in frame.groupby('event_id',sort=False):
        if event not in matches:
            continue
        size=len(matches[event])
        price=pd.to_numeric(rows.price,errors='coerce')
        usable=(np.isfinite(price)&price.gt(0)&
                ~rows.source_abstain_reason.eq('content_not_known_by_origin'))
        quotes=np.sort(price.loc[usable].to_numpy(float))
        if not len(quotes):
            continue
        result.loc[rows.index,'market_active_count']=size
        stats=np.quantile(quotes,[.25,.5,.75])
        for name,value in zip(('market_price_min','market_price_q25','market_price_median','market_price_q75'),
                              (quotes[0],*stats)):
            result.loc[rows.index,name]=value
        result.loc[rows.index,'price_to_market_median']=price.where(usable)/stats[1]
        result.loc[rows.index,'market_cheaper_active_count']=np.where(
            usable,np.searchsorted(quotes,price,side='left'),0).astype(np.int32)
        updated+=len(rows)
    return result,updated


def infer(frame, bundle, origin, records, known):
    if outcome_columns(frame) or not frame.index.equals(known.index) or known.isna().any() or (
            not pd.api.types.is_bool_dtype(known)):
        raise ValueError('Require source-only features and their verified overlap flags')
    schema=bundle['feature_columns']
    recipe=bundle['recipe']
    ratio_model=recipe==relative.RECIPE
    current_columns=set(schema)&CURRENT_MARKET
    if (recipe not in (RECIPE,relative.RECIPE)
            or (ratio_model and (current_columns or not set(relative.FIELDS).issubset(schema)))
            or any(k=='days_since_listing' or k.startswith(
                   ('market_','price_to_market_','price_to_prior_')) and k not in CURRENT_MARKET for k in schema)):
        raise ValueError('A model using market history cannot use this inventory gate')
    quality=(relative.gate if ratio_model else gate)(frame,bundle['training_support'],origin)
    stock,polls=evidence_at_origin(frame,records,origin)
    reasons=quality.reasons.mask(quality.serve&stock.ne(''),stock)
    source=frame.source_abstain_reason
    if not source.isin(['','content_not_known_by_origin','missing_verified_semantics']).all():
        raise ValueError('Bad source evidence metadata')
    reasons=reasons.mask(source.ne(''),source)
    reasons=reasons.mask(reasons.eq('')&known,'known_training_or_calibration_id_or_text')
    served=reasons.eq('')
    p=np.full((len(frame),len(HORIZONS),3),np.nan)
    if served.any():
        p[served]=apply_mix(forecast(bundle,frame.loc[served]),bundle['prior'],bundle['prior_weight'])
    q=p[served]
    if not np.allclose(q.sum(axis=2),1.) or (np.diff(q[:,:,1:],axis=1)<-1e-9).any():
        raise ValueError('Snapshot forecast must preserve cumulative competing risks')
    report={'listings':len(frame),'served':int(served.sum()),
            'known_fit_or_calibration_rows':int(known.sum()),
            'inventory_failure_rows':stock[stock.ne('')].value_counts().to_dict(),
            'abstained_by_reason':reasons[~served].value_counts().to_dict(),'poll_audit':polls}
    if ratio_model:
        report['normalized_inventory_shift_by_event']=quality.shift
    else:
        shifts={}
        for event,rows in frame.loc[quality.reasons.eq('distribution_shift')].groupby('event_id'):
            rates={k:float((~pd.to_numeric(rows[k],errors='coerce').between(*limits)).mean())
                   for k,limits in bundle['training_support'].items()}
            shifts[str(event)]={'rows_before_other_abstention':len(rows),'outside_rate':rates,
                                'shift_fields':[key for key,value in rates.items() if value>TAIL_LIMIT]}
        report['absolute_inventory_shift_by_event']=shifts
    return p,served,report


def verify_features(folder, source):
    from evidence_jsonl import read_records
    meta=read(folder/'report.json')
    proof=source/'snapshot_evidence.json'
    source_hash=sha(proof)
    data=folder/'features.joblib'
    if (meta['status']!='source_only_features' or meta['outcome_paths']!=[]
            or meta['source_evidence_sha256']!=source_hash or meta['features_sha256']!=sha(data)):
        raise ValueError('Need verified source-only features of the same capture')
    stamp=pd.Timestamp(meta['contract']['start_jst'])
    logs={p.name:p for p in source.glob('observation_*.jsonl')}
    pins={n:h for n,h in read(proof)['evidence_hashes'].items() if n.startswith('observation_')}
    if not logs or set(logs)!=set(pins) or any(sha(path)!=pins[name] for name,path in logs.items()):
        raise ValueError('Complete poll evidence changed or does not match its receipt')
    features=joblib.load(data)
    if not features.landmark_at.eq(stamp).all():
        raise ValueError('Need the exact feature origin time')
    return features,stamp,[item for log in logs.values() for item in read_records(log)],source_hash


def run(a):
    if a.output.exists() or (a.save_weights is not None and a.save_weights.exists()):
        raise FileExistsError('Choose a new output')
    if a.save_weights is not None and free_at(a.save_weights)<WEIGHT_MIN_BYTES:
        raise OSError('Candidate weight saving needs the existing 256 MiB reserve')
    scoring=bool(a.diagnostic_target)
    if any((a.diagnostic_target,a.score_legacy_scope,a.score_legacy_roster)) and not (
            scoring and a.score_legacy_scope and a.score_legacy_roster and a.rebuild_verified_stock
            and a.save_weights is None):
        raise ValueError('Use the inspected endpoint and both legacy receipts together, without weight saving')
    if a.ratio_experiment and not (a.rebuild_verified_stock and scoring):
        raise ValueError('The normalized inventory model is an explicitly paired development experiment')
    pack=load_development(a.prepared,a.calibration,a.development)
    from control_decision_overlap import registry
    from demand_inference import source_overlap_flags
    from train_decision_refresh import old_feature_schema
    source,origin,polls,digest=verify_features(a.features,a.source)
    if origin!=pack['dev_start']:
        raise ValueError('Development replay must use exactly the already evaluated origin')
    train,cal,dev=(pack[k] for k in ('train','cal','dev'))
    n,c=current_only(*old_feature_schema(joblib.load(pack['base']),'demand'))
    tick=perf_counter()
    bundle=fit_one(train,'demand',n,c,4)
    prior=prior_for(train,'demand')
    weight,_=learn_weight([(cal,forecast(bundle,cal))],prior,'demand')
    bundle.update(recipe=RECIPE,training_support=profile_training(train),prior=prior,prior_weight=weight,
                  development_through_jst=str(pack['dev_end']),protocol_sha256=pack['protocol'])
    fit_elapsed=perf_counter()-tick
    # For the already-inspected origin report the fit/calibration exclusion.
    # The future-use roster must additionally include the whole selection origin.
    fit_scope,_=registry(pd.concat([train,cal],ignore_index=True),pack['mapping'])
    full_scope,groups=registry(pd.concat([train,cal,dev],ignore_index=True),pack['mapping'])
    known,known_counts=source_overlap_flags(source,origin,a.source,fit_scope)
    pre=infer(source,bundle,origin,polls,known)[1] if scoring and not a.ratio_experiment else None
    rows_rebuilt=0
    if a.rebuild_verified_stock:
        source,rows_rebuilt=rebuild_stock(source,polls,origin)
    absolute_predictions=None
    absolute_report=None
    if a.ratio_experiment:
        absolute_predictions,pre,absolute_report=infer(source,bundle,origin,polls,known)
        a_train,a_cal=relative.ratios(train),relative.ratios(cal)
        r_n=[k for k in n if k not in CURRENT_MARKET]+list(relative.FIELDS)
        r_c=[k for k in c if k not in CURRENT_MARKET]
        anchor=perf_counter()
        normalized=fit_one(a_train,'demand',r_n,r_c,4)
        r_weight,_=learn_weight([(a_cal,forecast(normalized,a_cal))],prior,'demand')
        normalized.update(recipe=relative.RECIPE,training_support=relative.profile_training(a_train),
                          prior=prior,prior_weight=r_weight,development_through_jst=str(pack['dev_end']),
                          protocol_sha256=pack['protocol'])
        fit_elapsed=perf_counter()-anchor
        bundle=normalized
        source=relative.ratios(source)
    p,served,report=infer(source,bundle,origin,polls,known)
    memory=BytesIO()
    joblib.dump(bundle,memory,compress=3)
    payload=memory.getvalue()
    result_digest=sha256(payload).hexdigest()
    recovered=joblib.load(BytesIO(payload))
    p2,served2,_=infer(source,recovered,origin,polls,known)
    np.testing.assert_array_equal(p,p2)
    pd.testing.assert_series_equal(served,served2)
    if sha(a.source/'snapshot_evidence.json')!=digest or any(sha(Path(p))!=d for p,d in pack['guards'].items()):
        raise ValueError('Candidate reproducibility inputs changed')
    previous=read(a.existing/'report.json')
    old_file=a.existing/'demand_candidate.joblib'
    if (previous['status']!='non_sealable_retrospective_smoke'
            or previous['stats']['source_evidence_sha256']!=digest
            or previous['prediction_sha256']!=sha(old_file)):
        raise ValueError('Previous coverage diagnostic uses another origin')
    old=joblib.load(old_file).query('horizon_days==1').loc[:,KEYS+['served']].rename(columns={'served':'old'})
    same=source[KEYS].assign(new=served).merge(old,on=KEYS,how='outer',indicator=True,validate='one_to_one')
    if not same._merge.eq('both').all():
        raise ValueError('Old and snapshot diagnostics use different natural source keys')
    result={'status':'one_archived_origin_coverage_not_prospective',**report,'fit_seconds':fit_elapsed,
            'coverage_comparison':{'existing_candidate':int(same.old.sum()),'snapshot_candidate':int(same.new.sum()),
                'both':int((same.old&same.new).sum()),'new_only':int((~same.old&same.new).sum()),
                'old_only':int((same.old&~same.new).sum()),'fit_scopes_differ':True},
            'training_rows':len(train),'calibration_rows':len(cal),'known_during_replay':known_counts,
            'weight_from_memory_sha256':result_digest,'weight_from_memory_bytes':len(payload),
            'development_scope_listing_groups':groups,'protocol_sha256':sha(PROTOCOL),
            'source_jst':str(origin),'source_evidence_sha256':digest,'no_post_origin_inputs_in_forecast':True,
            'recomputed_current_market_from_exact_poll':a.rebuild_verified_stock,
            'source_rows_with_recomputed_market':rows_rebuilt,
            'training_and_selection_used_historical_archives':True,'adoption_verified':False,
            'same_predictions_after_weight_reload':True,'weight_saved':False}
    if a.ratio_experiment:
        result.update(absolute_current_inventory_control=absolute_report,
                      recipe=relative.RECIPE,prior_weight=bundle['prior_weight'])
    if scoring:
        from demand_snapshot_score import score_repair
        print('Reconstructing observed states for paired development scoring',flush=True)
        result['paired_development_diagnostic']=score_repair(
            a,pack,source,origin,digest,pre,served,p,prior,fit_scope,absolute_predictions)
    if a.save_weights is not None:
        if free_at(a.save_weights)<WEIGHT_MIN_BYTES:
            raise OSError('Storage reserve dropped during candidate fit')
        a.save_weights.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix='m19_snapshot_fit_',dir=a.save_weights.parent) as temp:
            dest=Path(temp)/'candidate'
            dest.mkdir()
            (dest/'weights.joblib').write_bytes(payload)
            joblib.dump(full_scope,dest/'development_identities.joblib',compress=3)
            (dest/'report.json').write_text(json.dumps({
                'status':'development_candidate_not_frozen','recipe':RECIPE,
                'model_sha256':result_digest,'index_sha256':sha(dest/'development_identities.joblib'),
                'training_data_and_selection_sha256':pack['guards'],'protocol_sha256':pack['protocol'],
                'development_data_through_jst':str(pack['dev_end'])},indent=2),encoding='utf-8')
            dest.rename(a.save_weights)
        result['weight_saved']=True
    with a.output.open('x',encoding='utf-8') as out:
        json.dump(result,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write('\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('source','features','prepared','calibration','development','existing','output'):
        parser.add_argument('--'+field,type=Path,required=True)
    parser.add_argument('--save-weights',type=Path)
    parser.add_argument('--rebuild-verified-stock',action='store_true')
    parser.add_argument('--ratio-experiment',action='store_true')
    for field in ('diagnostic-target','score-legacy-scope','score-legacy-roster'):
        parser.add_argument('--'+field,type=Path)
    opts=parser.parse_args()
    for field,value in vars(opts).items():
        if isinstance(value,Path):
            setattr(opts,field,value.resolve())
    result=run(opts)
    print(json.dumps({k:v for k,v in result.items() if k!='paired_development_diagnostic'},
                     ensure_ascii=False,indent=2))
