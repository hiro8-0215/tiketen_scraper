"""Source-only existing inference and explicitly partial local-CSV diagnostics.

No fitting, network, invented observations, or production model replacement.
Missing arrival histories leave alternative/policy accuracy unmeasured.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from progress import Progress, atomic_json
from stage_process import run_stage
from stage_cache import file_hash


def inference_frame(frame):
    # Saved poll dictionaries are label-generation metadata, not prediction
    # inputs. Avoid pandas repeatedly deep-copying this large list. Keep all
    # columns and the small anomaly/provenance attributes unchanged.
    frame.attrs.pop('collection_records', None)
    return frame


def predict_worker(args):
    model_dir = ROOT/'decision_support_models'/('demand_state_model' if args.kind == 'demand' else 'alternative_arrival_model')
    os.environ['DECISION_ARTIFACT_ROOT'] = str(args.model_root.resolve())
    sys.path.insert(0, str(model_dir))
    import data_loader
    import inference
    data_loader.MANUAL_DIR = args.manual_dir
    if args.kind == 'demand':
        data_loader.FAIR_PRICE_CACHE = args.prices
    loader = data_loader.load_tickets
    inference.load_tickets = lambda *a, **kw: inference_frame(loader(*a, **kw))
    result = inference.predict(args.source, pd.Timestamp(args.as_of))
    result.to_csv(args.output, index=False)
    print(f'{args.kind}: saved {len(result):,} source-only predictions to {args.output}', flush=True)


def stable_demand_label(initial, later, start, horizon, proven_timezone=False):
    """Do not silently choose UTC/JST for an unproven future CSV timestamp.

Report only labels invariant under the two recorded project clock conventions.
This is a conservative diagnostic, NOT a substitute for provenance certification.
"""
    from observation import demand_label
    if later is None:
        return -1, 'missing_target'
    base = demand_label(initial, later, start, horizon)
    if proven_timezone:
        return base, 'proven_local_clock' if base >= 0 else 'unknown'
    shifted = later.copy()
    for column in ['last_observed_at', 'sold_at']:
        value = shifted.get(column)
        if pd.notna(value):
            shifted[column] = value + pd.Timedelta(hours=9)
    other = demand_label(initial, shifted, start, horizon)
    if base == other and base >= 0:
        return base, 'invariant_under_utc_or_jst'
    return -1, 'clock_sensitive' if base != other else 'unknown'


def performance_times(frame):
    day = pd.to_datetime(frame.perf_date, errors='coerce').dt.normalize()
    clock = frame.get('perf_time', pd.Series('', index=frame.index)).fillna('').astype(str)
    parts = clock.str.extract(r'(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?')
    hour = pd.to_numeric(parts.hour, errors='coerce').fillna(23).clip(0, 23)
    minute = pd.to_numeric(parts.minute, errors='coerce').fillna(59).clip(0, 59)
    return day + pd.to_timedelta(hour, unit='h') + pd.to_timedelta(minute, unit='m')


def review(source, target, model_root, output, compare_root=None):
    import joblib
    from run_retraining import read_json, check_target
    from evaluation_scope import completed_model_root, verify_cutoff_origin
    from snapshot_inputs import load_raw, canonical_frame, identity_map
    from observation import snapshot_end
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, average_precision_score
    output.mkdir(parents=True, exist_ok=False)
    progress = Progress(output/'progress.json')
    state = {'status': 'running', 'evaluation_version': 'local_csv_clock_sensitivity_diagnostic_v1',
             'source': str(source), 'target': str(target), 'training_executed': False,
             'network_executed': False, 'production_updated': False, 'horizons_days': [1, 3, 5, 7]}
    atomic_json(output/'manifest.json', state)
    try:
        _, moment = check_target(source)
        if completed_model_root(source) != model_root:
            raise ValueError('Explicit candidate is not the completed exact source-target training bundle')
        verify_cutoff_origin(model_root, source)
        training = read_json(model_root.parent/'training_state.json')
        prepared = Path(training['observed_dir'])
        source_normalized = prepared/'inputs/target'
        if not source_normalized.is_dir():
            raise ValueError('Frozen source-time input is missing')
        manuals = output/'manual_masters'; manuals.mkdir()
        for name in ['artist', 'venue', 'tour']:
            matches = list((prepared/'frozen_context').glob('*_master_'+name+'.csv'))
            if len(matches) != 1:
                raise ValueError('Frozen manual context is ambiguous: ' + name)
            shutil.copy2(matches[0], manuals/f'master_{name}.csv')
        roots = {'candidate': model_root}
        if compare_root:
            roots['existing'] = compare_root
        guards = {str(p.resolve()): file_hash(p) for root in roots.values()
                  for p in [root/'demand_state_model/demand_state.joblib', root/'alternative_arrival_model/alternative_arrival.joblib', root/'buy_timing_model/policy.json']}
        guards[str(ROOT/'hybrid_AI_model16/artifacts/model16.joblib')] = file_hash(ROOT/'hybrid_AI_model16/artifacts/model16.joblib')
        from snapshot_storage import storage_files
        for folder in [source, target, manuals]:
            files = list(folder.glob('master_*.csv')) if folder == manuals else storage_files(folder)
            guards.update({str(p.resolve()): file_hash(p) for p in files})
        prefix = [sys.executable, '-u', '-X', 'utf8']
        prices = output/'fair_prices.csv'
        progress.phase('Model16 source-only fair prices')
        run_stage(prefix+[str(ROOT/'decision_support_models/model16_price_bridge/build_fair_price_cache.py'),
                          '--data-dir',str(source_normalized),'--output',str(prices)], HERE, output/'run.log')
        all_predictions = {}
        for role, root in roots.items():
            role_dir = output/role; role_dir.mkdir()
            env = dict(os.environ, DECISION_ARTIFACT_ROOT=str(root), PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
            for kind in ['demand', 'alternative']:
                progress.phase(role+': '+kind+' source-only inference')
                command = prefix+[str(Path(__file__).resolve()), '--worker', '--kind', kind, '--source',str(source_normalized),
                                  '--model-root',str(root),'--manual-dir',str(manuals),'--prices',str(prices),
                                  '--as-of',str(moment),'--output',str(role_dir/(kind+'.csv'))]
                run_stage(command, HERE, output/'run.log', env=env)
            for profile in ['safety', 'balanced', 'savings']:
                progress.phase(role+': buy decisions '+profile)
                run_stage(prefix+[str(ROOT/'decision_support_models/buy_timing_model/inference.py'),
                                  '--demand',str(role_dir/'demand.csv'),'--alternative',str(role_dir/'alternative.csv'),
                                  '--profile',profile,'--output',str(role_dir/f'buy_{profile}.csv')], HERE, output/'run.log', env=env)
            all_predictions[role] = pd.read_csv(role_dir/'demand.csv', dtype={'ticket_id': str})
        progress.phase('Local target identity and conservative clock review')
        initial_raw, later_raw = load_raw(source), load_raw(target)
        identities = identity_map([initial_raw, later_raw])
        initial = canonical_frame(initial_raw, identities).set_index('ticket_id', drop=False)
        later = canonical_frame(later_raw, identities).set_index('logical_id', drop=False)
        initial['performance_at'] = performance_times(initial)
        # A file's presence does not prove validity or normalize raw CSV clocks.
        # This entry deliberately remains a two-clock diagnostic even if an
        # evidence file is subsequently added; certified evaluation uses the
        # regular validation runner instead.
        proven = False
        earliest_end = snapshot_end(later_raw)
        report = {**state, 'status': 'partial_validation', 'prediction_time_jst': str(moment),
                  'target_stored_end': str(earliest_end), 'target_timezone_proven': proven,
                  'scope': 'CSV endpoint diagnostic; not a certified all-model future evaluation',
                  'clock_rule': 'Proven timestamps only' if proven else 'Labels must agree under stored naive timestamps and naive+9h; no clock convention is silently selected.',
                  'models': {}, 'alternative_accuracy': {'status': 'not_evaluated', 'reason': 'No new arrival/continuous observation evidence imported; CSV final prices are not initial prices.'},
                  'buy_accuracy': {'status': 'not_evaluated', 'reason': 'Certified alternative outcomes and real purchase execution are unavailable. Action predictions only.'}}
        labels_out = []
        for h in [1, 3, 5, 7]:
            deadline = moment + pd.Timedelta(days=h)
            ids = set.intersection(*(set(f.ticket_id) for f in all_predictions.values()))
            hlabels = {}
            reasons = {}
            for ticket in sorted(ids):
                if ticket not in initial.index:
                    continue
                row = initial.loc[ticket]
                if pd.notna(row.performance_at) and row.performance_at <= deadline:
                    label, reason = -1, 'event_ended_before_horizon'
                elif earliest_end < deadline:
                    label, reason = -1, 'horizon_not_mature_under_both_clocks'
                else:
                    future = later.loc[row.logical_id] if row.logical_id in later.index else None
                    label, reason = stable_demand_label(row, future, moment, h, proven)
                reasons[reason] = reasons.get(reason, 0)+1
                if label >= 0:
                    hlabels[ticket] = label
                labels_out.append({'ticket_id':ticket,'horizon_days':h,'true_state':label,'label_scope':reason})
            for role, predictions in all_predictions.items():
                part = predictions[predictions.ticket_id.isin(hlabels)].copy()
                y = part.ticket_id.map(hlabels).to_numpy(int)
                p = part[[f'p_active_{h}d',f'p_sold_{h}d',f'p_deleted_{h}d']].to_numpy(float)
                result = {'prediction_rows':len(predictions), 'paired_prediction_rows':len(ids), 'labelled_rows':len(part),
                          'label_reasons': reasons, 'metrics_scope': 'conditional_clock_invariant_endpoint_diagnostic',
                          'class_counts':{str(k):int((y==k).sum()) for k in [0,1,2]}}
                if len(y):
                    result.update(accuracy=float(accuracy_score(y,p.argmax(axis=1))), log_loss=float(log_loss(y,p,labels=[0,1,2])),
                                  always_active_accuracy=float((y==0).mean()),
                                  sold_roc_auc=float(roc_auc_score(y==1,p[:,1])) if len(set(y==1))==2 else None,
                                  sold_pr_auc=float(average_precision_score(y==1,p[:,1])) if (y==1).any() else None,
                                  sold_recall=float(((y==1)&(p.argmax(axis=1)==1)).sum()/(y==1).sum()) if (y==1).any() else None)
                report['models'].setdefault(role,{})[str(h)] = result
        pd.DataFrame(labels_out).to_csv(output/'demand_endpoint_labels.csv', index=False)
        for p, digest in guards.items():
            if file_hash(Path(p)) != digest:
                raise ValueError('Input/model changed during review: '+p)
        report['guards'] = guards
        atomic_json(output/'report.json', report)
        state.update(status='partial_validation', report=str(output/'report.json'))
        progress.finish()
        print(json.dumps({k:v for k,v in report.items() if k!='guards'},ensure_ascii=False,indent=2),flush=True)
        return report
    except BaseException as error:
        state.update(status='failed', error=str(error)); progress.fail(error); raise
    finally:
        atomic_json(output/'manifest.json',state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--kind',choices=['demand','alternative'])
    for name in ['source','target','model-root','output','manual-dir','prices','compare-root']:
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--as-of')
    args=parser.parse_args()
    if args.worker:
        predict_worker(args)
    else:
        for name in ['source','target','model_root','output']:
            if getattr(args,name) is None:parser.error('Missing '+name)
        review(args.source.resolve(),args.target.resolve(),args.model_root.resolve(),args.output.resolve(),
               args.compare_root.resolve() if args.compare_root else None)


if __name__=='__main__':
    main()
