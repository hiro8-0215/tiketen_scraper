"""Join actual source-time prices and demand; keep missing tasks explicitly unavailable."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from demand_controls import pair
from origin_cohort import KEYS,validate
from registration import read,read_registration,sha

PRICE_TASKS=('reference_price','conditional_sale_price')


def unavailable(keys, reason):
    return keys.assign(served=False,candidate=np.nan,abstain_reason=reason)


def add_alternative(inputs, keys, source_sha, origin):
    if inputs is None:
        return unavailable(keys,'same_performance_candidate_untrained'),None
    receipt=read(inputs/'report.json')
    asset=inputs/'alternative.joblib'
    if (receipt['status']!='alternative_component_only_not_sealable'
            or receipt['source_evidence_sha256']!=source_sha
            or pd.Timestamp(receipt['source_jst']).tz_localize('Asia/Tokyo')!=origin
            or receipt['outcomes_read'] is not False
            or sha(asset)!=receipt['output_sha256']):
        raise ValueError('Alternative component is not bound to the same outcome-free source')
    item=joblib.load(asset)
    index=['slot',*KEYS,'horizon_days']
    validate(item,index)
    same=keys.merge(item[index],on=index,how='outer',validate='one_to_one',indicator=True)
    if not same._merge.eq('both').all():
        raise ValueError('Alternative component changed the exact natural source cohort')
    if not receipt['same_performance_candidate_available'] and item.served.any():
        raise ValueError('No learned alternative component exists for the new same-performance target')
    return item,receipt


def run(price,demand,features,legacy_scope,prior_scope,output,alternative=None):
    if output.exists():
        raise FileExistsError(output)
    report_p=read(price/'report.json')
    report_d=read(demand/'report.json')
    frame_proof=features/'report.json'
    source=read(frame_proof)
    old_report=read(legacy_scope/'demand_origin_report.json')
    old_path=legacy_scope/'demand_origin_predictions.joblib'
    prior_path=prior_scope/'demand_prior.json'
    prior=read(prior_path)
    scope=read(legacy_scope/'scope.json')
    demand_path=demand/'demand_candidate.joblib'
    origin=pd.Timestamp(report_p['source_origin_jst'])
    source_sha=report_p['source_evidence_sha256']
    if (report_p['status']!='non_sealable_source_smoke' or
            report_d['status']!='non_sealable_retrospective_smoke'
            or source['status']!='source_only_features' or source['outcome_paths']!=[]
            or source['source_evidence_sha256']!=source_sha
            or sha(frame_proof)!=report_d['input_report_sha256']
            or source['contract']['demand_weights_sha256']!=report_d['model_sha256']
            or scope['contract']['source']!=source_sha
            or sha(legacy_scope/'scope.json')!=old_report['scope_sha256']
            or old_report['model_sha256']!=read_registration()['inputs']['baseline_sha256']['demand_comparators']
            or old_report['observed_outcome_files_read']!=0
            or pd.Timestamp(old_report['origin_jst']).tz_localize('Asia/Tokyo')!=origin
            or pd.Timestamp(report_d['origin_jst']).tz_localize('Asia/Tokyo')!=origin
            or sha(old_path)!=old_report['predictions_sha256']
            or sha(demand_path)!=report_d['prediction_sha256']
            or sha(prior_path)!=read(prior_scope/'fixed_training_prior/report.json')['model_sha256']):
        raise ValueError('Forecasts were not built from the exact same verified source')
    price_tables={}
    for task in PRICE_TASKS:
        path=price/(task+'.joblib')
        if sha(path)!=report_p['forecast_files'][path.name]:
            raise ValueError('Archived price output has changed')
        price_tables[task]=joblib.load(path)
    new,stats=pair(joblib.load(demand_path),joblib.load(old_path).query("recipe=='multiclass'"),
                   prior['probabilities'],no_upstream_price=True)
    sites=new.loc[new.horizon_days.eq(1),['slot',*KEYS]]
    validate(sites,['slot',*KEYS])
    order_set=set(map(tuple,sites[['slot',*KEYS]].to_numpy()))
    for task,frame in price_tables.items():
        validate(frame,['slot',*KEYS])
        if set(map(tuple,frame[['slot',*KEYS]].to_numpy()))!=order_set:
            raise ValueError(f'{task} did not preserve the demand cohort')
    alt,alt_receipt=add_alternative(alternative,new[['slot',*KEYS,'horizon_days']],source_sha,origin)
    records={**price_tables,'demand':new,'alternative':alt}
    # This diagnostic deliberately lacks the manifest fields required by seal().
    # In particular a blank alternative forecast is never a prospective model result.
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m19_common_',dir=output.parent) as tmp:
        stage=Path(tmp)/'joined'
        stage.mkdir()
        hashes={}
        for task,frame in records.items():
            p=stage/(task+'.joblib')
            joblib.dump(frame,p,compress=3)
            hashes[p.name]=sha(p)
        result={'status':'partial_development_bundle_not_sealable','source_jst':str(origin),
                'source_evidence_sha256':source_sha,'source_rows':len(sites),
                'served_at_origin':{**{task:int(f.served.sum()) for task,f in price_tables.items()},
                 'demand':stats['jointly_served_at_1d'],'alternative':int(
                     (alt.served&alt.horizon_days.eq(1)).sum())},
                'alternative_status':('paired_component_diagnostic_only' if alt_receipt is not None and
                                      alt_receipt['same_performance_candidate_available'] else
                                      'untrained_for_same_performance_target'),
                'alternative_alignment':alt_receipt['horizons'] if alt_receipt is not None else None,
                'buy_policy':'not_available_no_recommendation','outcome_paths':[],
                'output_sha256':hashes,'adoption_verified':False,'production_promotion':False}
        (stage/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        stage.rename(output)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('price','demand','features','legacy-scope','prior-scope','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--alternative',type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.price,a.demand,a.features,a.legacy_scope,a.prior_scope,a.output,a.alternative),indent=2))
