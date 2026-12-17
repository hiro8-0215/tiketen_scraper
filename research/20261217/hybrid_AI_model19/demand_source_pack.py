"""Build as-of demand features directly from a verified source-only snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import joblib
import numpy as np
import pandas as pd

from downstream import ROOT,VALIDATION,free_at
from registration import read,sha

DECISION=ROOT/'decision_support_models/demand_state_model'
SOURCE_COLUMNS=['ticket_id','event_id','landmark_at','first_observed_at','last_observed_at','created_at_unix']


def configure():
    sys.path[:0]=[str(DECISION),str(VALIDATION)]


def cache_details(scope, origin, source_hash, semantic_schema):
    plan=read(scope/'scope.json')
    p=scope/'decision_semantic_features.csv'
    report=scope/'decision_semantic_report.json'
    meta=read(report)
    if (plan['status']!='source_only' or plan.get('target') is not None
            or plan['contract'].get('source')!=source_hash
            or pd.Timestamp(plan['start_jst'])!=origin):
        raise ValueError('Semantic input is not bound to this source-only origin')
    if (meta['status']!='completed' or not meta.get('quality_gate_passed')
            or meta['schema_version']!=semantic_schema or meta['sha256']!=sha(p)):
        raise ValueError('Decision semantic cache does not match its verified receipt')
    return p,{str(f):sha(f) for f in (scope/'scope.json',report,p)}


def asof_states(universe, origin, spike_times):
    """No pending, estimated, unknown or later terminal state enters inventory."""
    f=universe
    clock=f.last_observed_at.le(origin)&f.first_observed_at.le(origin)
    for name in ('state_checked_at','content_checked_at','description_checked_at'):
        if name in f:
            clock&=f[name].isna()|f[name].le(origin)
    sold=(f.status.eq('sold')&f.observation_state.eq('sold_confirmed')
          &f.sold_at_source.eq('transition_observed')&f.sold_at.le(f.last_observed_at)
          &~f.sold_at.isin(spike_times))
    erased=f.status.eq('deleted')&f.observation_state.eq('deleted_confirmed')
    active=f.status.eq('listing')&f.observation_state.eq('active')
    safe=f.loc[clock&(sold|erased|active)].copy()
    safe['sold_at']=safe.sold_at.where(safe.status.eq('sold'))
    return safe


def keep_semantics(active, cache, required, numeric, schema, origin):
    example=pd.read_csv(cache,dtype={'text_hash':str},low_memory=False)
    if (example.text_hash.duplicated().any() or set(required)-set(example)
            or not example.semantic_schema_version.eq(schema).all()):
        raise ValueError('Semantic table has ambiguous hashes or the wrong version')
    valid=example.semantic_source.ne('parse_error')&example[required].notna().all(axis=1)
    for col in numeric:
        v=pd.to_numeric(example[col],errors='coerce')
        valid &= np.isfinite(v)
        example[col]=v
    keys=active.raw_description.fillna('').astype(str).str.strip().map(
         lambda s:hashlib.sha256(s.encode('utf-8')).hexdigest())
    rows=active.assign(semantic_text_hash=keys).merge(
        example.loc[valid,['text_hash',*required]],how='left',left_on='semantic_text_hash',
        right_on='text_hash',validate='many_to_one',sort=False)
    evidence_recent=pd.Series(False,index=rows.index)
    for col in ('content_checked_at','description_checked_at','state_checked_at'):
        if col in rows:
            evidence_recent|=rows[col].gt(origin)
    rows['source_abstain_reason']=np.select(
        [evidence_recent,rows['text_hash'].isna()],
        ['content_not_known_by_origin','missing_verified_semantics'],'')
    return rows.drop(columns='text_hash')


def source_frame(raw, origin, cache, feature_columns):
    from snapshot_inputs import canonical_frame,identity_map
    ids=identity_map([raw])
    return source_frame_from_canonical(canonical_frame(raw,ids),origin,cache,feature_columns)


def source_frame_from_canonical(universe, origin, cache, feature_columns):
    """The caller must obtain this universe from one verified source only."""
    from config import SEMANTIC_FEATURES,SEMANTIC_NUMERIC_FEATURES,SEMANTIC_SCHEMA_VERSION
    from data_loader import add_static_features,_bootstrap_sale_time_spikes
    from features import add_market_features
    from holdout_endpoint_audit import fresh_active
    active=fresh_active(universe,origin)
    if active.empty:
        raise ValueError('No fresh active listings in the source')
    def numeric_prices(f):
        f=f.copy()
        price=pd.to_numeric(f.price,errors='coerce')
        unavailable=(f.is_price_on_request.astype(str).str.lower().isin(['true','1'])
                     |f.price_source.eq('on_request'))
        f['price']=price.where(np.isfinite(price)&price.gt(0)&~unavailable)
        return f.assign(group_slug=f.source_file.str.removesuffix('_master.csv'))
    trustworthy=asof_states(universe,origin,_bootstrap_sale_time_spikes(universe))
    market=add_static_features(numeric_prices(trustworthy))
    frame=add_static_features(numeric_prices(active)).assign(landmark_at=origin)
    frame['days_until_event']=(frame.performance_at-origin).dt.total_seconds()/86400
    frame['days_since_listing']=(origin-frame.first_observed_at).dt.total_seconds()/86400
    frame=keep_semantics(frame,cache,SEMANTIC_FEATURES,SEMANTIC_NUMERIC_FEATURES,
                         SEMANTIC_SCHEMA_VERSION,origin)
    frame=add_market_features(frame,market,snapshot_as_of=origin,freshness_hours=2)
    cols=list(dict.fromkeys([*SOURCE_COLUMNS,*feature_columns,'source_abstain_reason']))
    if set(cols)-set(frame):
        raise ValueError('Raw-source feature schema misses trained fields: '+str(sorted(set(cols)-set(frame))))
    keys=['event_id','ticket_id']
    picked=frame[keys].merge(active[keys],on=keys,how='outer',indicator=True,validate='one_to_one')
    if not picked._merge.eq('both').all():
        raise ValueError('Demand features dropped or invented a listing')
    return frame[cols]


def build(source,scope,weights,output):
    configure()
    from config import SEMANTIC_SCHEMA_VERSION
    from snapshot_inputs import load_raw
    if output.exists():
        raise FileExistsError(output)
    if free_at(output)<16<<20:
        raise OSError('Need free room to write demand source features')
    timer=time.perf_counter()
    source_proof=source/'snapshot_evidence.json'
    source_sha=sha(source_proof)
    model=weights/'weights.joblib'
    model_proof=read(weights/'report.json')
    model_sha=sha(model)
    if model_sha!=model_proof['weights_sha256']:
        raise ValueError('Wrong saved demand weight')
    raw=load_raw(source)
    start=raw.last_observed_at.max()
    if pd.isna(start):
        raise ValueError('Missing verified origin time')
    cache,guards=cache_details(scope,start,source_sha,SEMANTIC_SCHEMA_VERSION)
    bundle=joblib.load(model)
    frame=source_frame(raw,start,cache,bundle['feature_columns'])
    guards.update({str(source_proof):source_sha,str(model):model_sha})
    guards.update({str(p):sha(p) for p in (
        Path(__file__),DECISION/'config.py',DECISION/'data_loader.py',DECISION/'features.py',
        VALIDATION/'snapshot_inputs.py',VALIDATION/'holdout_endpoint_audit.py')})
    read_seconds=time.perf_counter()-timer
    if any(sha(Path(p))!=digest for p,digest in guards.items()):
        raise ValueError('Demand feature inputs changed during calculation')
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m19_demand_source_',dir=output.parent) as tmp:
        stage=Path(tmp)/'computed'
        stage.mkdir()
        asset=stage/'features.joblib'
        joblib.dump(frame,asset,compress=3)
        result={'status':'source_only_features','contract':{'start_jst':str(start),'guards':guards,
                          'demand_weights_sha256':model_sha},
                'source_evidence_sha256':source_sha,'features_sha256':sha(asset),'outcome_paths':[],
                'source_rows':len(frame),'market_or_semantic_inputs_after_origin_used':False,
                'source_abstentions':{str(k):int(v) for k,v in frame.source_abstain_reason.value_counts().items()
                                      if k},'source_read_and_cached_features_seconds':read_seconds,
                'adoption_verified':False}
        (stage/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        stage.rename(output)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','semantic-scope','weights','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    result=build(a.source.resolve(),a.semantic_scope.resolve(),a.weights.resolve(),a.output.resolve())
    print(json.dumps({k:v for k,v in result.items() if k!='contract'},indent=2))
