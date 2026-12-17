"""Paired, explicitly retrospective scoring of demand rows added by inventory repair."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from adoption_gate import as_probs, check_paths
from downstream import HORIZONS,calibration
from endpoint_labels import build
from origin_cohort import align
from paired_outcomes import attach_outcomes
from registration import read,read_registration,sha

KEYS=['slot','event_id','ticket_id','horizon_days']
PROBS=['p_active','p_sold','p_deleted']


def classify(pre,post):
    return np.select([pre&post,~pre&post,pre&~post],
                     ['both_provided','newly_provided','no_longer_provided'],default='both_abstained')


def forecast_table(source,original,rebuilt,predicted,prior,absolute=None):
    rows=source[['event_id','ticket_id']].copy()
    rows['group']=classify(original,rebuilt)
    rows['provided_after_repair']=rebuilt
    return pd.concat([rows.assign(slot=1,horizon_days=h,candidate=list(predicted[:,j]),
                                  training_prior=[prior[j].copy() for _ in range(len(rows))],
                                  **({'absolute_inventory':list(absolute[:,j])} if absolute is not None else {}))
                      for j,h in enumerate(HORIZONS)],ignore_index=True)


def metrics(frame,models):
    if frame.empty:
        return {}
    y=frame.outcome.to_numpy(int)
    observed=np.eye(3)[y]
    loss={}
    scored={}
    for model in models:
        p=as_probs(frame,model,3)
        loss[model]=-np.log(np.clip(p[np.arange(len(p)),y],1e-12,1))
        scored[model]={'log_loss':float(loss[model].mean()),
                       'brier':float(np.square(observed-p).mean(axis=0).sum()),
                       'sold_ap':float(average_precision_score(y==1,p[:,1])) if np.unique(y==1).size==2 else None,
                       'sold_calibration':calibration(y,p,1)}
    delta=frame[['event_id']].assign(delta=loss['candidate']-loss['archived_multiclass'])
    for model in models[1:]:
        scored[model]['candidate_minus_this_log_loss']=float((loss['candidate']-loss[model]).mean())
    groups=delta.groupby('event_id',sort=False).delta.agg(['size','mean'])
    # Only one development origin: report event contributions, not a
    # confidence interval pretending the data are independent origins.
    return {'metrics':scored,'eventwise_delta_vs_archived':{
        str(e):{'known':int(n),'log_loss_delta':float(m)} for e,n,m in groups.itertuples()}}


def summarize(frame):
    result={}
    for h in HORIZONS:
        counts={}
        part=frame.loc[frame.horizon_days.eq(h)]
        cohorts={name:rows for name,rows in part.groupby('group')}
        cohorts['all_provided_after_repair']=part.loc[part.provided_after_repair]
        for name,g in cohorts.items():
            known=g.outcome.ge(0)
            usable=g.loc[known&g.provided_after_repair&g.archived_available&~g.demand]
            models=['candidate','archived_multiclass','training_prior']
            if name=='both_provided' and 'absolute_inventory' in frame:
                models.append('absolute_inventory')
            counts[name]={
                'source_rows':len(g),'unknown':int((~known).sum()),
                'known_before_pairing':int(known.sum()),
                'known_with_archived_but_overlap':int((known&g.archived_available&g.demand).sum()),
                'paired_rows':len(usable),
                'paired_classes':{str(k):int(usable.outcome.eq(k).sum()) for k in range(3)},
                **metrics(usable,models)}
        result[str(h)]=counts
    return result


def verify_legacy(directory,roster,source_hash,origin):
    lock=read_registration()['inputs']
    record=read(directory/'demand_origin_report.json')
    scope_path=directory/'scope.json'
    scope=read(scope_path)
    table=directory/'demand_origin_predictions.joblib'
    receipt=read(roster/'report.json')
    index=roster/'identities.joblib'
    if (scope['status']!='source_only' or scope.get('target') is not None
            or scope['contract']['source']!=source_hash
            or record['scope_sha256']!=sha(scope_path)
            or record['observed_outcome_files_read']!=0
            or pd.Timestamp(record['origin_jst'])!=origin
            or record['predictions_sha256']!=sha(table)
            or record['model_sha256']!=lock['baseline_sha256']['demand_comparators']
            or receipt['status']!='development_scope_reproduced'
            or receipt['member']!='archived_multiclass_recipe'
            or receipt['model_sha256']!=record['model_sha256']
            or receipt['protocol_sha256']!=lock['protocol_sha256']
            or receipt['index_sha256']!=sha(index)
            or pd.Timestamp(receipt['development_data_through_jst'])>=origin):
        raise ValueError('Archived comparator forecast or training roster does not match the source')
    import joblib
    before=joblib.load(table).query("recipe=='multiclass'")
    if not before.landmark_at.eq(origin).all():
        raise ValueError('Archived comparator has a different origin clock')
    return before,joblib.load(index)


def score_repair(a, pack, source, origin, source_hash, pre, served, forecasts, prior, fit_scope, absolute=None):
    from pathlib import Path
    scope=read(Path(pack['dev_meta']['scope'])/'scope.json')
    bound={str(p):sha(p) for p in (a.source/'snapshot_evidence.json',a.diagnostic_target/'snapshot_evidence.json')}
    if (scope.get('status')!='scoped' or scope['contract']['manifests']!=bound
            or pd.Timestamp(scope['start_jst'])!=origin
            or pd.Timestamp(scope['end_jst'])!=pack['dev_end']):
        raise ValueError('Only the original already-inspected development endpoint is permitted')
    old,old_scope=verify_legacy(a.score_legacy_scope,a.score_legacy_roster,source_hash,origin)
    natural=forecast_table(source,pre,served,forecasts,prior,absolute)
    control=align(source[['event_id','ticket_id']],old,PROBS,horizons=True)
    control['archived_available']=control[PROBS].notna().all(axis=1)
    control['archived_multiclass']=list(control[PROBS].to_numpy())
    check_paths(control.assign(slot=1,served=control.archived_available),['archived_multiclass'],3)
    natural=natural.merge(control[['event_id','ticket_id','horizon_days','archived_available','archived_multiclass']],
                          on=['event_id','ticket_id','horizon_days'],validate='one_to_one')
    _,labels,proof,exclusion=build(a.source,a.diagnostic_target,1,
                                  development_scopes={'demand':[fit_scope,old_scope]})
    if (proof['evidence']!=bound or pd.Timestamp(proof['observed_origin_jst']).tz_localize(None)!=origin
            or pd.Timestamp(proof['verified_through_jst']).tz_localize(None)!=pack['dev_end']):
        raise ValueError('Scoring evidence or its clock differs from the known development endpoints')
    scored=attach_outcomes('demand',natural,labels,proof['observed_origin_jst'])
    scored=scored.merge(exclusion,on=['event_id','ticket_id'],how='left',validate='many_to_one')
    if scored.demand.isna().any():
        raise ValueError('Missing overlap exclusions for some natural rows')
    return {'status':'one_already_used_origin_paired_diagnostic_only',
            'same_learned_weights_for_before_and_after':absolute is None,
            'prediction_improvement_unverified_prospectively':True,
            'participation_by_group':natural.query('horizon_days==1').group.value_counts().to_dict(),
            'endpoint_evidence':proof,'horizons':summarize(scored),'new_adoption_verified':False}
