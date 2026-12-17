"""One safe entry: historical OOF calibration + fixed-budget later diagnostics."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from run import ROOT, HERE, BASE, sha
from progress import Progress, atomic_json
from stage_process import run_stage
from replay_improvements import verify_hashes

POINTER=HERE/'artifacts/demand_refinement_latest.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def preflight(diagnostic):
    m=read(diagnostic/'manifest.json')
    if m.get('status')!='completed' or m.get('evaluation_purpose')!='posthoc_diagnostic_not_independent_test':
        raise ValueError('Use the completed corrected diagnostic, not legacy/uncompleted predictions')
    baseline=Path(m['baseline_run']); b=read(baseline/'manifest.json')
    if b.get('status')!='completed' or m['model_hashes']!=b['model_hashes']:
        raise ValueError('Frozen baseline/model provenance mismatch')
    model_dir=Path(m['model_root'])/'demand_state_model'
    state_path=Path(m['model_root']).parent/'training_state.json'
    state=read(state_path)
    if state.get('status')!='completed':
        raise ValueError('Historical training is not completed')
    guards={**b['model_hashes'],**b['manual_hashes'],**b['snapshot_hashes']}
    for stage in state['stages'].values():
        guards.update(stage['outputs'])
    fixed=[diagnostic/'manifest.json', diagnostic/'comparison.json',diagnostic/'strict_report.json',
           diagnostic/'demand_raw.csv',state_path]
    fixed += [p for i in [0,1] for p in (baseline/'inputs'/str(i)).iterdir() if p.is_file()]
    fixed += list((baseline/'manual_masters').glob('master_*.csv'))
    pair=Path(b['pairs'][0]);fixed.append(pair/'fair_prices.csv')
    observed=Path(state['observed_dir'])/'demand_observed.joblib'
    meta=read(observed.with_suffix('.manifest.json'))
    guards[str(observed)]=meta['frame_sha256'];fixed.append(observed.with_suffix('.manifest.json'))
    # Checkpoint identity is checked again against the exact frame and fold by
    # the worker; no checkpoint/model is fitted or overwritten here.
    for h in [1,3,5,7]:
        for fold in range(4):
            checkpoint=model_dir/f'crossfit_{h}d_{fold}.joblib'
            marker=checkpoint.with_suffix('.sha256')
            guards[str(checkpoint)]=marker.read_text().strip();fixed.append(marker)
    guards.update({str(p):sha(p) for p in fixed})
    verify_hashes(guards)
    second=ROOT/'tiketen_date_data/data_11_2'
    second_audit={'folder':str(second),'eligible_as_additional_date':False,
        'snapshot_evidence_present':(second/'snapshot_evidence.json').is_file(),
        'observation_log_count':len(list(second.glob('observation_*.jsonl'))),
        'arrival_evidence_present':(second/'arrival_evidence.jsonl').is_file(),
        'reason':'Not imported as a new evaluation date without same-version evidence; no times or labels fabricated.'}
    return m,b,guards,second_audit


def execute(diagnostic,check=False):
    print('[CHECK] saved models, old reports, observed frame and fold checkpoints',flush=True)
    m,b,guards,second=preflight(diagnostic)
    protocol={'method':'one fixed historical-prior-preserved class-bias/temperature candidate v2; regularization=0.01',
        'calibration_source':'historical group-excluded raw predictions; NOT in-sample full-fit scores',
        'base_model_training_executed':False,'calibration_fit_planned':not check,
        'ranking_budgets_fixed':[.05,.1,.2],
        'group_weights':'inverse repetition within classes; preserve original historical class frequencies, never 50/50',
        'shared_evaluation_identity_text_groups_excluded_from_calibration':True,
        'evaluation':'later out-of-fit posthoc diagnostic, NOT blind test',
        'candidate_selection_on_later_labels':False,'production_promotion':False,
        'additional_date_audit':second}
    if check:
        return {'status':'checked','guarded_files':len(guards),'protocol':protocol}
    folder=HERE/'artifacts'/('demand_refinement_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    progress=Progress(folder/'progress.json')
    manifest={'status':'running','diagnostic_run':str(diagnostic),'protocol':protocol,
              'base_model_training_executed':False,'calibration_fit_executed':False,'stages':{}}
    code=[HERE/name for name in ['run_demand_refinement.py','demand_refinement_worker.py',
        'demand_refinement_metrics.py','probability_calibration.py','snapshot_worker.py',
        'snapshot_inputs.py','observation.py','demand_observations.py','strict_summary.py','fit_first_common.py']]
    code += [BASE/'demand_state_model'/name for name in ['modeling.py','probability_paths.py',
               'calibration_bundle.py','inference.py','data_loader.py','features.py','config.py']]
    guards.update({str(p):sha(p) for p in code})
    manifest['guards']=guards
    atomic_json(folder/'protocol.json',protocol);atomic_json(folder/'manifest.json',manifest)
    env=dict(os.environ,DECISION_ARTIFACT_ROOT=m['model_root'],PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    def stage(name,script,*args):
        progress.phase(name)
        manifest['stages'][name]={'status':'running'}
        atomic_json(folder/'manifest.json',manifest)
        run_stage([sys.executable,'-u','-X','utf8',str(script),*map(str,args)],
                  HERE,folder/'run.log',env=env)
        manifest['stages'][name]['status']='completed'
        atomic_json(folder/'manifest.json',manifest)
    try:
        baseline=Path(m['baseline_run']);pair=Path(b['pairs'][0])
        stage('source features and evidence labels only; no model fitting',HERE/'snapshot_worker.py',
            '--kind','demand','--source',baseline/'inputs/0','--target',baseline/'inputs/1',
            '--prices',pair/'fair_prices.csv','--manual-dir',baseline/'manual_masters',
            '--output',folder/'context_only.csv','--export-frame',folder/'source_context.joblib','--labels-only')
        stage('historical OOF reconstruction, fixed calibration, later diagnostic',HERE/'demand_refinement_worker.py',
              '--output',folder,'--diagnostic',diagnostic,'--context',folder/'source_context.joblib')
        worker_guards=read(folder/'worker_guards.json')
        verify_hashes({**guards,**worker_guards})
        report=read(folder/'refinement_report.json')
        manifest.update(status='completed',calibration_fit_executed=report['calibration_fit_executed'],
            outputs={str(p):sha(p) for p in folder.iterdir() if p.name in {
                'calibration_candidate.json','refinement_report.json','candidate_predictions.csv',
                'original_predictions.csv','historical_raw_oof.csv','source_context.joblib','inference_parity.json'}})
        progress.finish()
    except BaseException as error:
        manifest.update(status='failed',error=str(error))
        progress.fail(error)
        raise
    finally:
        atomic_json(folder/'manifest.json',manifest)
    atomic_json(POINTER,{'folder':str(folder)})
    return {'status':'completed','folder':str(folder),'summary':compact_report(report),
            'base_model_training_executed':False,'calibration_fit_executed':True,'production_promotion':False}


def compact_report(report):
    fields=['selected_rows','selected_labelled_rows','selected_unknown_rows',
            'observed_precision','observed_sold_capture','observed_precision_lift']
    return {h:{'labelled_rows':r['labelled_rows'],
        'log_loss_before_after':[r[k]['log_loss'] for k in ['original','candidate']],
        'sold_pr_auc_before_after':[r[k].get('class_1_pr_auc') for k in ['original','candidate']],
        'top10_before':{k:r['original_ranking']['0.1'][k] for k in fields},
        'top10_after':{k:r['candidate_ranking']['0.1'][k] for k in fields}} for h,r in report['horizons'].items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic',type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--check',action='store_true');modes.add_argument('--results',action='store_true')
    args=p.parse_args()
    if args.results:
        folder=Path(read(POINTER)['folder'])
        manifest=read(folder/'manifest.json')
        if manifest.get('status')!='completed':
            raise ValueError('Demand refinement diagnostic is incomplete')
        verify_hashes(manifest['outputs'])
        result={'folder':str(folder),'summary':compact_report(read(folder/'refinement_report.json')),
                'scope':'posthoc diagnostic, not model promotion'}
    else:
        diagnostic=args.diagnostic or Path(read(HERE/'artifacts/diagnostic_latest.json')['folder'])
        result=execute(diagnostic.resolve(),args.check)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
