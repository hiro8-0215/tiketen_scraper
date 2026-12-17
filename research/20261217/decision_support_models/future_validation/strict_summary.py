"""Evidence-aware metrics and purged calibration comparisons; no model promotion."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from progress import Progress, atomic_json
from stage_process import run_stage
from sklearn.metrics import (log_loss, roc_auc_score, average_precision_score,
                             balanced_accuracy_score, precision_recall_fscore_support)
from probability_calibration import fit_calibration, apply_calibration, choose_positive_alert, alert_metrics


def probabilities(frame,kind):
    if kind=='demand':
        return frame[['p_active','p_sold','p_deleted']].to_numpy(float)
    values=frame.p_alternative.to_numpy(float)
    return np.column_stack([1-values,values])


def score(y,p):
    labels=np.arange(p.shape[1])
    result={'rows':len(y),'accuracy':float((p.argmax(1)==y).mean()),
        'balanced_accuracy':float(balanced_accuracy_score(y,p.argmax(1))) if len(np.unique(y)) > 1 else None,
        'log_loss':float(log_loss(y,p,labels=labels)),
        'brier_mean_columns':float(np.mean((np.eye(p.shape[1])[y]-p)**2)),
        'class_counts':{str(i):int((y==i).sum()) for i in labels},
        'mean_probabilities':p.mean(0).tolist()}
    for i in labels:
        precision,recall,f1,support=precision_recall_fscore_support(y,p.argmax(1),labels=[i],zero_division=0)
        result[f'class_{i}_precision']=float(precision[0])
        result[f'class_{i}_recall']=float(recall[0])
        result[f'class_{i}_f1']=float(f1[0])
        reliability=[]
        for left, right in zip(np.linspace(0,1,11)[:-1], np.linspace(0,1,11)[1:]):
            mask=(p[:,i]>=left)&((p[:,i]<right) if right<1 else (p[:,i]<=right))
            if mask.any():
                reliability.append({'lower':float(left),'upper':float(right),'rows':int(mask.sum()),
                    'mean_probability':float(p[mask,i].mean()),'observed_frequency':float((y[mask]==i).mean())})
        result[f'class_{i}_reliability_bins']=reliability
        if 0<(y==i).sum()<len(y):
            result[f'class_{i}_roc_auc']=float(roc_auc_score(y==i,p[:,i]))
            result[f'class_{i}_pr_auc']=float(average_precision_score(y==i,p[:,i]))
    return result


def adjust(p,prior,temperature,shrink):
    logits=np.log(np.clip(p,1e-12,1))/temperature
    logits-=logits.max(axis=1,keepdims=True)
    values=np.exp(logits); values/=values.sum(axis=1,keepdims=True)
    return (1-shrink)*values+shrink*prior


def compare(frame,kind,horizon):
    """Three disjoint dates: estimate prior, choose correction, untouched test."""
    times=sorted(frame.landmark_at.unique())
    if len(times)<3:
        return {'status':'insufficient_evidence','reason':'Need at least three independent prediction dates for fit/tune/test'}
    target='true_state' if kind=='demand' else 'true_alternative'
    tune_at,test_at=pd.Timestamp(times[-2]),pd.Timestamp(times[-1])
    fit=frame[(frame.landmark_at+pd.Timedelta(days=horizon)<tune_at)]
    tune=frame[(frame.landmark_at>=tune_at)&(frame.landmark_at+pd.Timedelta(days=horizon)<test_at)]
    test=frame[frame.landmark_at>=test_at]
    # Repeated listings must not leak between calibration, selection and test.
    # Exclude older observations of held-out tickets, rather than counting
    # them as independent examples merely because the dates differ.
    tune=tune[~tune.ticket_id.isin(test.ticket_id)]
    fit=fit[~fit.ticket_id.isin(pd.concat([tune.ticket_id,test.ticket_id]))]
    k=3 if kind=='demand' else 2
    for name,part in [('fit',fit),('tune',tune),('test',test)]:
        # Count independent tickets per class, not repeated daily rows.
        counts=part.drop_duplicates('ticket_id').groupby(target).size()
        if any(counts.get(i,0)<40 for i in range(k)):
            return {'status':'insufficient_evidence','reason':f'{name}: fewer than 40 independent tickets per class after horizon purge','counts':{str(key):int(n) for key,n in counts.items()}}
    counts=np.bincount(fit[target].to_numpy(int),minlength=k)+1
    prior=counts/counts.sum()
    class_calibration=fit_calibration(fit[target].to_numpy(int),probabilities(fit,kind))
    candidates=[]
    for temperature in [0.5,1.,2.,4.]:
        for shrink in [0.,0.25,0.5,0.75,1.]:
            p=adjust(probabilities(tune,kind),prior,temperature,shrink)
            candidates.append((log_loss(tune[target],p,labels=np.arange(k)),temperature,shrink,'prior_temperature'))
    calibrated_tune=apply_calibration(probabilities(tune,kind),class_calibration)
    candidates.append((log_loss(tune[target],calibrated_tune,labels=np.arange(k)),1.,0.,'class_bias'))
    _,temperature,shrink,method=min(candidates)
    original=probabilities(test,kind)
    y=test[target].to_numpy(int)
    selected_tune = calibrated_tune if method=='class_bias' else adjust(probabilities(tune,kind),prior,temperature,shrink)
    selected_test = (apply_calibration(original,class_calibration) if method=='class_bias'
                     else adjust(original,prior,temperature,shrink))
    alert = choose_positive_alert((tune[target].to_numpy(int)==1).astype(int),selected_tune[:,1])
    if alert.get('status')=='selected_on_tune_only':
        alert['held_out_test_metrics']=alert_metrics((y==1).astype(int),selected_test[:,1],alert['threshold'])
    return {'status':'compared_not_promoted','fit_rows':len(fit),'tune_rows':len(tune),'test_rows':len(test),
        'test_start':str(test_at),'candidate':{'method':method,'temperature':temperature,
            'shrink_to_past_prior':shrink,'prior':prior.tolist(),'class_calibration_fit_on_fit_only':class_calibration},
        'positive_alert':alert,
        'candidate_scope':'Per-horizon diagnostic only; needs joint horizon reconciliation before deployment',
        'original':score(y,original),'candidate_test':score(y,selected_test),
        'past_constant_baseline':score(y,np.tile(prior,(len(test),1)))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--brief',action='store_true',help='Print completion path; full metrics remain in JSON')
    args=parser.parse_args()
    progress = Progress(args.folder/'summary.progress.json')
    report={'evaluation_version':'snapshot_evidence_v4','training_executed':False,'models':{},
        'limitations':['Manual metadata uses current values. Snapshot availability is retrospective.',
                      'Repeated observations are not independent samples.',
                      'Missing collection coverage blocks negative alternative labels and reliable buy-policy evaluation.']}
    manifest = json.loads((args.folder/'manifest.json').read_text(encoding='utf-8'))
    report['evaluation_horizons_days'] = manifest.get('evaluation_horizons_days')
    report['model_root'] = manifest.get('model_root')
    report['evaluation_purpose'] = manifest.get('evaluation_purpose', 'frozen_future_validation')
    report['probability_projection_version'] = manifest.get('probability_projection_version')
    report['limitations'].append('Arrival labels mean first-observed physical listings, not a proven seller creation time; price/text require dated first-sighting evidence.')
    for kind in ['demand','alternative']:
        progress.phase(f'summary: load {kind} predictions')
        parts=[]
        for path in args.folder.glob(f'*/{kind}_all.csv'):
            try:
                f=pd.read_csv(path,parse_dates=['landmark_at'])
            except pd.errors.EmptyDataError:
                continue
            if not f.empty: parts.append(f)
        target='true_state' if kind=='demand' else 'true_alternative'
        section={'horizons':{}}
        report['models'][kind]=section
        if not parts:
            section.update(status='insufficient_evidence',reason='No fresh source listings')
            continue
        f=pd.concat(parts,ignore_index=True)
        valid=f[f[target].ge(0)].copy()
        valid.to_csv(args.folder/(kind+'_predictions.csv'),index=False)
        progress.phase(f'summary: {kind} metrics by horizon', f.horizon_days.nunique())
        for done, (h,all_rows) in enumerate(f.groupby('horizon_days'), 1):
            rows=all_rows[all_rows[target].ge(0)]
            value={'prediction_rows':len(all_rows),'labelled_rows':len(rows),'unknown_rows':int(all_rows[target].lt(0).sum()),'unique_tickets':rows.ticket_id.nunique(),'events':rows.event_id.nunique()}
            mature = all_rows.get('horizon_complete', pd.Series(False, index=all_rows.index)).eq(True)
            value['fully_matured_prediction_rows'] = int(mature.sum())
            value['assessment_status'] = ('partial_followup_diagnostic_only' if not mature.all()
                else 'single_class_diagnostic_only' if rows[target].nunique() < (3 if kind=='demand' else 2)
                else 'conditional_snapshot_evaluation')
            if len(rows):
                y=rows[target].to_numpy(int); p=probabilities(rows,kind)
                baseline=np.zeros_like(p); baseline[:,0]=1
                value['metrics']=score(y,p)
                value['metrics_scope'] = value['assessment_status']
                value['always_active_or_no_arrival']=score(y,baseline)
                value['calibration_comparison']=compare(rows.loc[mature.reindex(rows.index)],kind,int(h))
                value['all_classes_observed']=len(np.unique(y))==p.shape[1]
            else:
                value['status']='insufficient_evidence'
            section['horizons'][str(h)]=value
            progress.update(done)
    progress.phase('summary: align demand and alternative for buy policy')
    paths=[args.folder/(k+'_predictions.csv') for k in ['demand','alternative']]
    if all(p.exists() for p in paths):
        a,b=[pd.read_csv(p) for p in paths]
        keys=['ticket_id','landmark_at','horizon_days']
        joined=a.merge(b[keys+['true_alternative']],on=keys,validate='one_to_one')
        if len(joined) and joined.true_state.eq(1).any() and joined.true_alternative.nunique()==2:
            run_stage([sys.executable,'-u','-X','utf8',str(Path(__file__).with_name('worker.py')),'--kind','buy','--output',str(args.folder)], Path(__file__).parent, args.folder/'buy.log')
            report['buy_timing']=json.loads((args.folder/'buy_report.json').read_text(encoding='utf-8'))
            run_stage([sys.executable,'-u','-X','utf8',str(Path(__file__).with_name('policy_compare.py')),'--folder',str(args.folder)], Path(__file__).parent, args.folder/'buy.log')
            report['policy_comparison']=json.loads((args.folder/'policy_comparison.json').read_text(encoding='utf-8'))
        else:
            report['buy_timing']={'status':'insufficient_evidence','aligned_rows':len(joined),'reason':'Need observed sold outcomes and both alternative classes; no policy tuning on this sample'}
    else:
        report['buy_timing']={'status':'insufficient_evidence','reason':'No aligned certified labels'}
    atomic_json(args.folder/'strict_report.json',report)
    progress.finish()
    print(json.dumps({'status':'completed','report':str(args.folder/'strict_report.json')}
                     if args.brief else report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
