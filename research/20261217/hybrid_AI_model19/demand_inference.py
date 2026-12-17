"""Source-only scoring entry for the separately saved demand candidate."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import joblib
import numpy as np
import pandas as pd

from downstream import HORIZONS, ROOT, VALIDATION, forecast, free_at
from observed_burst import audit
from registration import read, read_registration, sha
from runtime_guard import gate


def outcome_columns(frame):
    return {c for c in frame if c.startswith(('state_','alternative_','potential_savings_','true_',
                                               'label_','future_','outcome')) or
            c in {'observed_sold_price', 'observed_sold_quantity'}}


def source_keys(frame, smoke):
    cols=['event_id','ticket_id']
    if smoke:
        if 'source_ticket_id' not in frame:
            raise ValueError('Archived normalized forecasts require their saved original source ID')
        frame=frame.assign(ticket_id=frame.source_ticket_id)
    if (frame[cols].isna().any().any() or frame.duplicated(cols).any()
            or frame.ticket_id.astype(str).str.contains(r'\|(?:ticket|created):').any()):
        raise ValueError('Use only unique original site IDs from the source snapshot')
    return frame


def predict_inputs(frame,bundle,origin,slot,*,known=None):
    if not 1<=slot<=5:
        raise ValueError('Provide the slot from the locked schedule')
    if outcome_columns(frame):
        raise ValueError('Input must not contain outcome columns')
    guard=gate(frame,bundle['training_support'],origin)
    flags=audit(frame)['events']
    high_risk=frame.event_id.astype(str).map(lambda x:flags[x]['risk_unconfirmed_observation_burst'])
    served=guard.serve&~high_risk
    reasons=guard.reasons.mask(guard.serve&high_risk,'unverified_observation_burst')
    if 'source_abstain_reason' in frame:
        reason=frame.source_abstain_reason
        if not reason.isin(['','content_not_known_by_origin','missing_verified_semantics']).all():
            raise ValueError('Unknown source evidence reason')
        reasons=reasons.mask(reason.ne(''),reason)
        served&=reason.eq('')
    if known is not None:
        if (not known.index.equals(frame.index) or known.isna().any()
                or not pd.api.types.is_bool_dtype(known)):
            raise ValueError('Demand overlap flags must cover the exact forecast cohort')
        reasons=reasons.mask(served&known,'known_demand_training_id_or_text')
        served&=~known
    t0=time.perf_counter()
    p=forecast(bundle,frame.loc[served]) if served.any() else np.empty((0,4,3))
    elapsed=time.perf_counter()-t0
    if p.shape!=(int(served.sum()),4,3) or not np.allclose(p.sum(axis=-1),1):
        raise ValueError('The demand probabilities lack a complete three-state path')
    if (np.diff(p[:,:,1:],axis=1)<-1e-9).any():
        raise ValueError('The demand probabilities violate competing-risk monotonicity')
    parts=[]
    for j,h in enumerate(HORIZONS):
        values=np.empty((len(frame),3)); values[:]=np.nan
        values[served.to_numpy()]=p[:,j,:]
        part=frame[['ticket_id','event_id']].assign(slot=slot,horizon_days=h,served=served,abstain_reason=reasons)
        parts.append(part.assign(candidate=list(values)))
    return pd.concat(parts,ignore_index=True), {'source_rows':len(frame),'served_rows':int(served.sum()),
                 'model_seconds_on_cached_features':elapsed,'shift':guard.shift,
                 'abstain_counts':{str(k):int(v) for k,v in reasons[~served].value_counts().items()}}


def source_overlap_flags(frame, origin, source, registry):
    from snapshot_inputs import canonical_frame,identity_map,load_raw
    raw=load_raw(source)
    if raw.last_observed_at.max()!=origin:
        raise ValueError('Demand features differ from the evidenced source time')
    ids=identity_map([raw])
    return overlap_from_canonical(frame,origin,canonical_frame(raw,ids),ids,registry)


def overlap_from_canonical(frame, origin, universe, ids, registry):
    from demand_overlap import overlap
    from holdout_endpoint_audit import fresh_active
    active=fresh_active(universe,origin)
    group=['event_id','ticket_id']
    known=overlap(active,ids,registry)
    result=frame[group].assign(_position=np.arange(len(frame))).merge(
        active[group].assign(known=known.any(axis=1)),on=group,how='outer',
        validate='one_to_one',indicator=True)
    if not result._merge.eq('both').all():
        raise ValueError('Demand features must cover the full verified natural cohort')
    return pd.Series(result.sort_values('_position').known.to_numpy(),index=frame.index), {
        'training_id_rows':int(known.seen_id.sum()),'training_text_rows':int(known.seen_text.sum()),
        'training_id_or_text_rows':int(known.any(axis=1).sum())}


def prepare_verified_source(source, scope, weights, roster, *, retrospective=False):
    """Read and canonicalize the exact source once for both features and overlap."""
    from demand_source_pack import cache_details, configure, source_frame_from_canonical
    configure()
    from config import SEMANTIC_SCHEMA_VERSION
    from demand_overlap import load_roster
    from snapshot_inputs import canonical_frame,identity_map,load_raw
    evidence=source/'snapshot_evidence.json'
    source_hash=sha(evidence)
    t0=time.perf_counter()
    raw=load_raw(source)
    origin=raw.last_observed_at.max()
    data_seconds=time.perf_counter()-t0
    if pd.isna(origin):
        raise ValueError('Missing verified forecast origin')
    t0=time.perf_counter()
    weight=weights/'weights.joblib'
    model_hash=sha(weight)
    record=read(weights/'report.json')
    if record['status']!='not_promoted' or record['weights_sha256']!=model_hash:
        raise ValueError('Need verified Model19 demand weights')
    registry,registry_receipt=load_roster(roster,model_hash)
    cutoff=record['contract']['training_cutoff_jst']
    if (registry_receipt['protocol_sha256']!=record['contract']['protocol']
            or registry_receipt['training_cutoff_jst']!=cutoff) or (
            not retrospective and pd.Timestamp(cutoff)>=origin):
        raise ValueError('Demand fit scope must be verified and strictly earlier than the forecast origin')
    bundle=joblib.load(weight)
    weight_seconds=time.perf_counter()-t0
    t0=time.perf_counter()
    cache,guards=cache_details(scope,origin,source_hash,SEMANTIC_SCHEMA_VERSION)
    ids=identity_map([raw])
    universe=canonical_frame(raw,ids)
    del raw
    frame=source_frame_from_canonical(universe,origin,cache,bundle['feature_columns'])
    feature_seconds=time.perf_counter()-t0
    t0=time.perf_counter()
    known,counts=overlap_from_canonical(frame,origin,universe,ids,registry)
    overlap_seconds=time.perf_counter()-t0
    if any(sha(Path(p))!=d for p,d in {**guards,str(evidence):source_hash,str(weight):model_hash}.items()):
        raise ValueError('Source evidence, cache or weights changed while building demand inputs')
    info={**counts,'source_read_seconds':data_seconds,
          'verified_weight_and_roster_load_seconds':weight_seconds,
          'source_features_with_existing_semantics_seconds':feature_seconds,
          'verified_source_reused_for_overlap':True,'overlap_computation_seconds':overlap_seconds,
          'overlap_included_repeat_source_read':False,'demand_weights_sha256':model_hash,
          'fit_roster_sha256':registry_receipt['index_sha256'],'semantic_cache_sha256':guards[str(cache)],
          'source_evidence_sha256':source_hash}
    return origin,frame,bundle,known,info


def run_direct(source, scope, weights, roster, output, slot, retrospective):
    if output.exists():
        raise FileExistsError(output)
    origin,frame,bundle,known,info=prepare_verified_source(
        source,scope,weights,roster,retrospective=retrospective)
    result,stats=predict_inputs(source_keys(frame,False),bundle,origin,slot,known=known)
    receipt={'status':'non_sealable_retrospective_smoke' if retrospective else 'component_forecast_only',
             'origin_jst':str(origin),'model_sha256':info['demand_weights_sha256'],
             'stats':{**stats,**info},'estimated_outcomes_evaluated':False,
             'baselines_attached':False,'outcome_paths':[]}
    return save_component(output,result,receipt)


def save_component(output, result, receipt):
    if free_at(output)<(16<<20):
        raise OSError('Not enough free space for requested forecast file')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='demand_source_',dir=output.parent) as temp:
        staged=Path(temp)/'result'
        staged.mkdir()
        out=staged/'demand_candidate.joblib'
        joblib.dump(result,out,compress=3)
        receipt={**receipt,'prediction_sha256':sha(out)}
        (staged/'report.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding='utf-8')
        staged.rename(output)
    return receipt


def run(prediction_inputs, report_path, folder, output, slot, smoke, *, overlap_folder=None, source=None):
    sys.path[:0]=[str(ROOT/'decision_support_models/demand_state_model'),str(VALIDATION)]
    pinned=read_registration()
    confirmation=read(folder/'report.json')
    model=folder/'weights.joblib'
    if (confirmation['status']!='not_promoted' or sha(model)!=confirmation['weights_sha256']
            or confirmation['contract']['protocol']!=pinned['inputs']['protocol_sha256']):
        raise ValueError('Wrong saved demand candidate')
    meta=read(report_path)
    if sha(prediction_inputs)!=meta['features_sha256']:
        raise ValueError('Source feature proof mismatch')
    archived=meta['status']=='retrospective_features_no_fit'
    if not (meta['status']=='source_only_features' or (smoke and archived)):
        raise ValueError('This feature set is not verified for the requested evaluation mode')
    origin=pd.Timestamp(meta['contract']['start_jst'])
    if not archived:
        if meta.get('outcome_paths') != []:
            raise ValueError('Outcome paths disallowed before forecasting')
        if source is None or overlap_folder is None:
            raise ValueError('Raw-source demand requires verified source and reconstructed fit scope')
        if (meta['contract'].get('demand_weights_sha256')!=confirmation['weights_sha256']
                or not meta.get('contract',{}).get('guards')
                or any(sha(Path(p))!=digest for p,digest in meta['contract']['guards'].items())):
            raise ValueError('Source features no longer match their pinned inputs and weight')
    if not smoke and pd.Timestamp(confirmation['contract']['training_cutoff_jst'])>=origin:
        raise ValueError('Candidate is not earlier than this prediction origin')
    frame=joblib.load(prediction_inputs)
    # Only this explicit non-prospective smoke pathway accepts historical
    # archives, after discarding their outcome fields. It cannot be sealed.
    if archived:
        frame=frame.drop(columns=list(outcome_columns(frame)))
    frame=source_keys(frame,archived)
    known, details=None,{}
    if source is not None or overlap_folder is not None:
        if source is None or overlap_folder is None:
            raise ValueError('Supply both the source evidence and demand fit scope')
        from demand_overlap import load_roster
        registry,proof=load_roster(overlap_folder,confirmation['weights_sha256'])
        if proof['training_cutoff_jst']!=confirmation['contract']['training_cutoff_jst']:
            raise ValueError('The demand fit scope cutoff differs')
        evidence=source/'snapshot_evidence.json'
        before=sha(evidence)
        if not archived and meta.get('source_evidence_sha256')!=before:
            raise ValueError('Demand features were not generated from this verified source')
        known,details=source_overlap_flags(frame,origin,source,registry)
        if sha(evidence)!=before:
            raise ValueError('Demand source evidence changed during inference')
        details.update(source_evidence_sha256=before,fit_index_sha256=proof['index_sha256'])
    result,stats=predict_inputs(frame,joblib.load(model),origin,slot,known=known)
    stats.update(details)
    receipt={'status':'non_sealable_retrospective_smoke' if smoke else 'component_forecast_only',
             'origin_jst':str(origin),'input_report_sha256':sha(report_path),
             'model_sha256':sha(model),'stats':stats,
             'estimated_outcomes_evaluated':False,'baselines_attached':False}
    return save_component(output,result,receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('weights','output'):
        p.add_argument('--'+k,required=True,type=Path)
    for k in ('features','feature-report','semantic-scope'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--slot',required=True,type=int)
    p.add_argument('--retrospective-smoke',action='store_true')
    p.add_argument('--fit-overlap',type=Path)
    p.add_argument('--source',type=Path)
    a=p.parse_args()
    if a.semantic_scope:
        if not (a.source and a.fit_overlap) or (a.features or a.feature_report):
            p.error('Direct source preparation requires --source, --semantic-scope and --fit-overlap only')
        print(run_direct(a.source.resolve(),a.semantic_scope.resolve(),a.weights.resolve(),
                         a.fit_overlap.resolve(),a.output.resolve(),a.slot,a.retrospective_smoke))
    else:
        if not (a.features and a.feature_report):
            p.error('Provide --features and --feature-report, or request --semantic-scope')
        print(run(a.features.resolve(),a.feature_report.resolve(),a.weights.resolve(),a.output.resolve(),
                  a.slot,a.retrospective_smoke,
                  overlap_folder=a.fit_overlap.resolve() if a.fit_overlap else None,
                  source=a.source.resolve() if a.source else None))
