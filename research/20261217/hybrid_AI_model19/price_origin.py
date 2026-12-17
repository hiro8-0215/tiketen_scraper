"""Source-time prices for two distinct Model19 development tasks."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import joblib
import numpy as np
import pandas as pd

from origin_cohort import KEYS
from registration import ROOT, read, read_registration, sha
from temporal_price import SCHEMA, predict as predict_reference

sys.path[:0] = [str(ROOT/'hybrid_AI_model18'),str(ROOT/'decision_support_models/future_validation')]
from ask_refresh import predict as predict_conditional
from holdout_endpoint_audit import fresh_active
from snapshot_inputs import canonical_frame, identity_map, load_raw

REFERENCE_RECIPE = 'past_market'
CONDITIONAL_SCHEMA = ('asof_ask','days_since_listing','days_until_event','asof_quantity',
                      'market_active_count','market_active_median','market_sold_median',
                      'ask_to_active_median','ask_to_sold_median','description_length')


def public_quotes(frame):
    px=pd.to_numeric(frame.price,errors='coerce')
    request=(frame.get('is_price_on_request',pd.Series('',index=frame.index)).astype(str).str.lower().isin(['true','1'])
             | frame.get('price_source',pd.Series('',index=frame.index)).eq('on_request'))
    return px.where(px.gt(0)&np.isfinite(px)&~request)


def known_at(frame,origin):
    known=pd.Series(True,index=frame.index)
    for name in ('state_checked_at','content_checked_at','description_checked_at'):
        if name in frame:
            known&=frame[name].isna()|frame[name].le(origin)
    return known


def make_features(universe, origin):
    """No own or sibling asking prices enter the reference input matrix."""
    active=fresh_active(universe,origin)
    if active.empty:
        raise ValueError('No verified fresh listings at the forecast origin')
    quantity=pd.to_numeric(active.quantity,errors='coerce')
    asof=known_at(active,origin)
    good=quantity.gt(0)&np.isfinite(quantity)&quantity.mod(1).eq(0)&asof
    sold=universe.loc[universe.status.eq('sold')&universe.observation_state.eq('sold_confirmed')
                      &universe.sold_at_source.eq('transition_observed')&universe.sold_at.lt(origin)
                      &universe.last_observed_at.between(universe.sold_at,origin,inclusive='left')
                      &known_at(universe,origin)]
    prior=public_quotes(sold).groupby(sold.event_id).median()
    prior_global=float(public_quotes(sold).median()) if not sold.empty else np.nan
    reference=active[KEYS].assign(
        days_since_listing=(origin-active.first_observed_at).dt.total_seconds()/86400,
        days_until_event=(active.performance_at-origin).dt.total_seconds()/86400,
        asof_quantity=quantity.where(good),
        description_length=active.raw_description.fillna('').str.len(),
        market_active_count=active.event_id.map(active.loc[good].event_id.value_counts()),
        market_sold_median=active.event_id.map(prior),source_context_known=asof)
    official=public_quotes(active).where(good)
    market=active.event_id.map(official.groupby(active.event_id).median())
    conditioned=reference.assign(asof_ask=official,market_active_median=market,
        market_active_count=active.event_id.map(active.loc[official.notna()].event_id.value_counts()),
        ask_to_active_median=official/market,ask_to_sold_median=official/reference.market_sold_median)
    return reference, conditioned, prior_global


def matched_weights(folder, weight_name):
    record=read(folder/'report.json')
    artifact=folder/weight_name
    if sha(artifact)!=record['outputs'][weight_name]:
        raise ValueError('Saved price weights differ from their receipts')
    return joblib.load(artifact),record


def forecast(universe, origin, ref, cond):
    reference, conditioned, prior_global=make_features(universe,origin)
    if ref['feature_schema'][REFERENCE_RECIPE]!=SCHEMA[REFERENCE_RECIPE]:
        raise ValueError('Reference features differ from verified weights')
    if cond['name']=='residual_manual' or ('cols' in cond and tuple(cond['cols'])!=CONDITIONAL_SCHEMA):
        raise ValueError('Cannot silently substitute or omit conditional features')
    f=reference[KEYS].copy()
    g=conditioned[KEYS].copy()
    offer=conditioned.asof_ask.notna()
    # Training requires a real quantity. Missing dates can be imputed by a tree
    # but are not served here because no reliable event deadline is available.
    reliable=(reference.asof_quantity.gt(0)&reference.days_since_listing.ge(0)
              &reference.days_until_event.gt(0))
    f['prior_event_median']=reference.market_sold_median.fillna(prior_global)
    f['candidate']=np.nan
    if reliable.any():
        f.loc[reliable,'candidate']=predict_reference(ref['recipes'][REFERENCE_RECIPE],
                                                      reference.loc[reliable],REFERENCE_RECIPE)
    f['served']=reliable&f.prior_event_median.gt(0)
    f['candidate']=f.candidate.where(f.served)
    f['abstain_reason']=np.select([~reliable,f.prior_event_median.isna()],
                                  ['missing_quantity_or_event_clock','no_verified_past_market'],'')
    g['retain_initial_ask']=conditioned.asof_ask
    g['candidate']=np.nan
    g['served']=reliable&offer
    if g.served.any():
        g.loc[g.served,'candidate']=predict_conditional(cond,conditioned.loc[g.served])
    g['abstain_reason']=np.select([~reliable,~offer],
                                  ['missing_quantity_or_event_clock','missing_public_ask'],'')
    for item in (f,g):
        item.loc[~reference.source_context_known,'abstain_reason']='content_not_known_by_origin'
    return f,g


def match_reference_controls(reference, controls):
    keys=['frozen_model16','frozen_model18','prior_event_median','candidate']
    frame=reference.merge(controls,on=KEYS,how='outer',validate='one_to_one',indicator=True)
    if not frame._merge.eq('both').all():
        raise ValueError('Reference candidate and controls use different source cohorts')
    observed=frame[keys].astype(float)
    okay=np.isfinite(observed).all(axis=1)&observed.gt(0).all(axis=1)
    frame['abstain_reason']=frame.abstain_reason.mask(frame.served&~okay,'comparison_input_unavailable')
    frame['served']=frame.served&okay
    return frame.drop(columns='_merge')


def smoke(source, reference_folder, conditional_folder, cache=None, cache_digest=None, overlap_bundle=None,
          output_bundle=None, slot=1):
    read_registration()
    manifest=source/'snapshot_evidence.json'
    evidence=sha(manifest)
    raw=load_raw(source)
    start=pd.Timestamp(raw.last_observed_at.max())
    if pd.isna(start):
        raise ValueError('No verified source clock')
    ids=identity_map([raw])
    universe=canonical_frame(raw,ids)
    ref,_=matched_weights(reference_folder,'candidates.joblib')
    cond,_=matched_weights(conditional_folder,'candidate.joblib')
    t=time.perf_counter()
    ref_price, cond_price=forecast(universe,start,ref,cond)
    elapsed=time.perf_counter()-t
    # Perturb every active ask (including every other listing's price), without
    # touching sold-history quotes. Independent reference outputs must not move.
    perturbed=universe.copy()
    listing=perturbed.status.eq('listing')
    perturbed.loc[listing,'price']='30071'
    ref2,cond2=forecast(perturbed,start,ref,cond)
    pd.testing.assert_frame_equal(ref_price,ref2)
    if sha(manifest)!=evidence:
        raise ValueError('Source evidence changed during forecast')
    report={'status':'non_sealable_source_smoke','source_rows':len(ref_price),
            'source_origin_jst':start.tz_localize('Asia/Tokyo').isoformat(),
            'source_evidence_sha256':evidence,
            'ref_candidate_rows_without_model16_18_gate':int(ref_price.served.sum()),
            'conditional_candidate_rows':int(cond_price.served.sum()),
            'reference_unchanged_when_all_asks_replaced':True,
            'conditional_baseline_rows_changed':int((cond_price.retain_initial_ask.fillna(-1)
                                                      !=cond2.retain_initial_ask.fillna(-1)).sum()),
            'cached_raw_universe_forecast_seconds_single_trial':elapsed,
            'outcome_files_read':0,'adoption_verified':False}
    price_tables={'reference_price':ref_price,'conditional_sale_price':cond_price}
    if output_bundle is not None and (cache is None or overlap_bundle is None or not 1<=slot<=5):
        raise ValueError('Require both comparison evidence and fit evidence before writing forecast tables')
    if overlap_bundle is not None:
        from price_overlap import load_roster, overlap
        weight_digests={'reference_price':sha(reference_folder/'candidates.joblib'),
                        'conditional_sale_price':sha(conditional_folder/'candidate.joblib')}
        registry,proof=load_roster(overlap_bundle,expected_models=weight_digests)
        active=fresh_active(universe,start)
        report['fit_roster_sha256']=proof['index_sha256']
        report['overlap_is_development_only']=bool(start<=pd.Timestamp(proof['training_cutoff_jst']))
        counts={}
        for label,table in [('reference_price',ref_price),('conditional_sale_price',cond_price)]:
            flagged=overlap(active,ids,registry[label])
            marker=active[KEYS].assign(duplicate=flagged.any(axis=1))
            tested=table.merge(marker,on=KEYS,validate='one_to_one')
            counts[label]={'seen_id':int(flagged.seen_id.sum()),'seen_description':int(flagged.seen_text.sum()),
                           'seen_id_or_description':int(flagged.any(axis=1).sum()),
                           'provided_without_known_fit_overlap':int((tested.served&~tested.duplicate).sum())}
            if label=='reference_price':
                ref_price=tested
            else:
                price_tables[label]=tested
        report['candidate_fit_overlap']=counts
    if cache is not None:
        from price_legacy_baselines import manual_controls, source_controls
        out,_=source_controls(universe,ids,start,cache,cache_digest,manual_controls())
        combined=match_reference_controls(ref_price,out)
        report['reference_paired_control_rows']=int(combined.served.sum())
        report['reference_paired_control_share']=float(combined.served.mean())
        report['reference_control_cache_sha256']=cache_digest
        if 'duplicate' in combined:
            report['reference_paired_control_rows_excluding_candidate_fit_overlap']=int(
                (combined.served&~combined.duplicate).sum())
        price_tables['reference_price']=combined
    if output_bundle is not None:
        if output_bundle.exists():
            raise FileExistsError(output_bundle)
        output_bundle.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix='m19_prices_',dir=output_bundle.parent) as tmp:
            stage=Path(tmp)/'written'
            stage.mkdir()
            report['forecast_files']={}
            report['price_weights_sha256']=weight_digests
            report['slot']=slot
            for task,table in price_tables.items():
                table=table.copy()
                hit=table['served']&table['duplicate']
                table.loc[hit,'served']=False
                table.loc[hit,'abstain_reason']='known_price_training_id_or_text'
                table=table.drop(columns='duplicate').assign(slot=slot)
                dest=stage/(task+'.joblib')
                joblib.dump(table,dest,compress=3)
                report['forecast_files'][dest.name]=sha(dest)
            (stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            stage.rename(output_bundle)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','reference','conditional'):
        p.add_argument('--'+field,required=True,type=Path)
    p.add_argument('--legacy-cache',type=Path)
    p.add_argument('--expected-cache-sha256')
    p.add_argument('--fit-overlap',type=Path)
    p.add_argument('--report',type=Path)
    p.add_argument('--output-bundle',type=Path)
    p.add_argument('--slot',type=int,default=1)
    a=p.parse_args()
    if bool(a.legacy_cache)!=bool(a.expected_cache_sha256):
        p.error('Legacy cache and its expected digest are required together')
    result=smoke(a.source.resolve(),a.reference.resolve(),a.conditional.resolve(),
                 a.legacy_cache,a.expected_cache_sha256,a.fit_overlap,a.output_bundle,a.slot)
    if a.report:
        with a.report.open('x',encoding='utf-8') as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
