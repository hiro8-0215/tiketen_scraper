"""Audit, frozen snapshot validation, then optional chronological comparison."""
import argparse
import json
import shutil
import sys
import os
from importlib import metadata
from pathlib import Path
from datetime import datetime
import pandas as pd
from observation import read_snapshot, snapshot_end, audit, demand_label, coverage_records, covered, arrival_records
from run import ROOT, BASE, HERE, MODELS, sha, save
from snapshot_inputs import prepare_snapshot
from snapshot_inputs import pair_identities
from snapshot_storage import has_master_files, storage_files, shared_code_paths
from progress import Progress, atomic_json
from stage_process import run_stage
from stage_cache import StageCache, fingerprint
from coverage_diagnostics import audit_event_coverage
from decision_support_models.demand_state_model.probability_paths import PROJECTION_VERSION
from evaluation_scope import (normalize_horizons, prediction_horizons,
                              validate_policy_horizons, completed_model_root,
                              validate_future_window, validate_prediction_time,
                              verify_cutoff_origin)


def label_readiness(source, target, progress=None, horizons=(1, 3, 5, 7)):
    if progress:
        progress.phase('preflight: snapshot identities and arrival evidence')
    identities = pair_identities([source, target])
    raw = read_snapshot(source, identities)
    later = read_snapshot(target, identities).set_index('logical_id')
    start = snapshot_end(raw)
    state = raw.get('observation_state', pd.Series('', index=raw.index))
    active = raw[raw.status.eq('listing') & state.eq('active') &
                 raw.last_observed_at.ge(start-pd.Timedelta(hours=2))]
    records = coverage_records([source, target])
    by_event = {event: [r for r in records if r.get('event_id') == event]
                for event in active.event_id.unique()}
    # Validate first-sighting JSONL before LLM/price inference, not only when
    # the alternative worker eventually needs these records.
    arrivals = arrival_records(target)
    counts = {}
    for h in horizons:
        if progress:
            progress.phase(f'preflight {h}d: demand labels', len(active))
        values = []
        for done, (_, row) in enumerate(active.iterrows(), 1):
            values.append(demand_label(row, later.loc[row.logical_id] if row.logical_id in later.index else None, start, h))
            if progress:
                progress.update(done)
        counts[str(h)] = {'inventory_coverage_diagnostics': [audit_event_coverage(
            by_event[event], event, start, start+pd.Timedelta(days=h)) for event in by_event],
            'endpoint_demand_counts_before_event_filter': {
            str(label): values.count(label) for label in [-1, 0, 1, 2]},
            'events_with_certified_continuous_coverage': sum(covered(records, event, start,
                start+pd.Timedelta(days=h)) for event in active.event_id.unique()),
            'events_with_certified_inventory_coverage': sum(covered(records, event, start,
                start+pd.Timedelta(days=h), purpose='inventory') for event in active.event_id.unique())}
    return {'source': str(source), 'target': str(target), 'prediction_time_jst': str(start),
            'fresh_confirmed_active': len(active), 'horizons': counts,
            'arrival_evidence_records': sum(len(values) for values in arrivals.values()),
            'note': 'No model or semantic inference. Final counts also exclude events ending before horizon.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--data-dir',type=Path)
    p.add_argument('--source-dir',type=Path,help='Evaluate one explicit source/target pair')
    p.add_argument('--horizons', type=int, nargs='+', help='Future evaluation only, e.g. 1 3 5; training stays 1/3/5/7')
    models = p.add_mutually_exclusive_group()
    models.add_argument('--model-root', type=Path, help='Isolated new-model root; never falls back to production')
    models.add_argument('--retraining-target', type=Path, help='Use completed isolated models trained for this exact target snapshot')
    p.add_argument('--no-stage-cache', action='store_true', help='Recompute inference stages for an explicit comparison')
    p.add_argument('--allow-cutoff-origin', action='store_true', help='Verify exact training snapshot before allowing an equal-time origin')
    p.add_argument('--output-dir', type=Path, help='New run-local result directory; never reuse or overwrite an existing one')
    args=p.parse_args()
    if args.check and args.prepare:
        p.error('--check and --prepare cannot be combined')
    requested = normalize_horizons(args.horizons)
    model_root = (completed_model_root(args.retraining_target) if args.retraining_target
                  else args.model_root.resolve() if args.model_root else None)
    model_paths = ([model_root/'demand_state_model/demand_state.joblib',
                    model_root/'alternative_arrival_model/alternative_arrival.joblib',
                    model_root/'buy_timing_model/policy.json', MODELS[-1]] if model_root else MODELS)
    reports = [(model_root/k if model_root else BASE/k/'artifacts')/'training_report.json'
               for k in ['demand_state_model', 'alternative_arrival_model']]
    import joblib
    if requested:
        for path in model_paths[:2]:
            prediction_horizons(joblib.load(path), requested)
        validate_policy_horizons(json.loads(model_paths[2].read_text(encoding='utf-8')), requested)
    child_env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    if model_root:
        child_env['DECISION_ARTIFACT_ROOT'] = str(model_root)
    else:
        child_env.pop('DECISION_ARTIFACT_ROOT', None)
    print('[START] frozen validation; no training. Preparing snapshot audit.', flush=True)
    cutoff=max(pd.Timestamp(json.loads(path.read_text(encoding='utf-8'))['observation_cutoff']) for path in reports)
    price_baseline=json.loads((ROOT/'hybrid_AI_model16/artifacts/incremental_baseline.json').read_text(encoding='utf-8'))
    cutoff=max(cutoff,pd.Timestamp(price_baseline['training_cutoff']))
    snapshots=[]
    if args.source_dir:
        if not args.data_dir:
            p.error('--source-dir requires --data-dir')
        snapshots = [(snapshot_end(read_snapshot(path)), path.resolve())
                     for path in [args.source_dir, args.data_dir]]
        validate_prediction_time(cutoff, snapshots[0][0], args.allow_cutoff_origin)
        if snapshots[0][0] >= snapshots[1][0]:
            raise ValueError('Require source observation < target observation')
        if args.allow_cutoff_origin:
            if model_root is None:
                raise ValueError('Exact-cutoff origin requires an isolated completed model root')
            verify_cutoff_origin(model_root, args.source_dir)
    else:
        if args.allow_cutoff_origin:
            raise ValueError('Exact-cutoff origin requires an explicit source/target pair')
        for folder in (ROOT/'tiketen_date_data').glob('data_*'):
            if folder.is_dir() and has_master_files(folder):
                end=snapshot_end(read_snapshot(folder))
                if end > cutoff:
                    snapshots.append((end,folder))
        snapshots.sort(key=lambda item:(item[0],str(item[1])))
        if args.data_dir:
            limit=snapshot_end(read_snapshot(args.data_dir))
            snapshots=[item for item in snapshots if item[0]<=limit]
    output=(args.output_dir.resolve() if args.output_dir else
            HERE/'artifacts'/('strict_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    output.mkdir(parents=True)
    progress = Progress(output/'progress.json')
    hashes={str(path.resolve()):sha(path) for path in [*model_paths, *reports]}
    manifest={'status':'running','evaluation_version':'snapshot_evidence_v4','training_executed':False,
        'probability_projection_version': PROJECTION_VERSION,
        'evaluation_purpose': 'frozen_future_validation',
        'model_hashes':hashes,'training_cutoff':str(cutoff),'pairs':[],
        'evaluation_horizons_days': list(requested) if requested else None,
        'exact_cutoff_origin_verified': args.allow_cutoff_origin,
        'model_root': str(model_root) if model_root else None,
        'limitations':['Current manual metadata is used; historical versions are unavailable.',
                      'No certified inventory log or gaps over 2h mean no negative alternative-arrival labels.',
                      'Current inventory uses a bounded 2h last-confirmed-active assumption, not continuous historical presence.',
                      'Comparability requires equal recorded semantic fields; differs from legacy unknown-wildcard labels.']}
    atomic_json(output/'manifest.json',manifest)
    if not args.check:
        atomic_json(HERE/'artifacts/active.json', {'folder':str(output), 'pid':os.getpid()})
    # Audit/input setup is guarded below too: an error must not leave a
    # misleading running manifest.
    stage_number = 0
    cache = StageCache(HERE/'artifacts/stage_cache')
    manifest['stages'] = {}
    def execute(script,*parameters, stage=None):
        nonlocal stage_number
        stage_number += 1
        name = stage or f'{stage_number}: {script.name}'
        progress.phase(name)
        manifest['current_stage'] = name
        manifest['stages'][name] = {'status':'running'}
        atomic_json(output/'manifest.json',manifest)
        def heartbeat(value):
            manifest['stages'][name].update(value)
            atomic_json(output/'manifest.json',manifest)
            progress.update(0, force=True, child=value)
        run_stage([sys.executable,'-u','-X','utf8',str(script),*map(str,parameters)],
                  script.parent, output/'run.log', heartbeat, env=child_env)
        manifest['stages'][name]['status'] = 'completed'
        atomic_json(output/'manifest.json',manifest)

    def cached(stage, script, outputs, *parameters):
        # Hash every actual dependency, not just filenames or existence. Legacy
        # outputs have no trusted completion marker and are not imported.
        code_dirs = [HERE, BASE/'model16_price_bridge', BASE/'demand_state_model',
                     BASE/'alternative_arrival_model', BASE/'buy_timing_model',
                     ROOT/'hybrid_AI_model16', ROOT/'hybrid_AI_model15']
        guards = {**{str(ROOT/name):value for name,value in hashes.items()},
                  **manifest['manual_hashes'], **manifest['snapshot_hashes']}
        for directory in code_dirs:
            guards.update({str(path):sha(path) for path in directory.glob('*.py')})
        guards.update({str(path):sha(path) for path in shared_code_paths()})
        for path in [ROOT/'semantic_feature_data/semantic_features.csv',
                     ROOT/'semantic_feature_data/semantic_manifest.json',
                     ROOT/'hybrid_AI_model16/artifacts/oof_predictions_model16.csv']:
            guards[str(path)] = sha(path)
        versions = {'python':sys.version}
        for package in ['numpy', 'pandas', 'scikit-learn', 'joblib', 'lightgbm', 'catboost']:
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = 'not installed'
        dependencies = {'files':guards, 'runtime':versions,
                        'exact_cutoff_origin_verified': args.allow_cutoff_origin,
                        'evaluation_horizons_days': list(requested) if requested else None}
        # Validate run-local normalized files too; use stable role/name keys
        # so a new output directory does not invalidate a legitimate cache.
        normalized = {}
        local_guards = {}
        for role in ['--source', '--target', '--data-dir']:
            if role in parameters:
                folder = Path(parameters[parameters.index(role)+1])
                for path in folder.iterdir():
                    if path.is_file():
                        value = sha(path)
                        normalized[role+'/'+path.name] = value
                        local_guards[str(path)] = value
        dependencies['normalized_inputs'] = normalized
        key = fingerprint(stage, dependencies)
        if '--prices' in parameters:
            price_path = Path(parameters[parameters.index('--prices')+1])
            # The path is run-local; fingerprint its contents, not its path.
            dependencies['price_cache'] = sha(price_path)
            key = fingerprint(stage, dependencies)
        if not args.no_stage_cache and cache.restore(key, outputs):
            print(f'[REUSE] {stage}: verified input/model/manual/semantic/code and output hashes', flush=True)
            manifest['stages'][stage] = {'status':'completed', 'reused':True, 'cache_key':key}
            manifest['current_stage'] = stage
            progress.phase(f'REUSE {stage}', len(outputs))
            progress.update(len(outputs), force=True, status='completed')
            atomic_json(output/'manifest.json',manifest)
            return
        execute(script,*parameters, stage=stage)
        if any(sha(Path(path)) != value for path,value in {**guards, **local_guards}.items()):
            raise RuntimeError('Stage dependencies changed during execution; refusing cached completion')
        if '--prices' in parameters and sha(price_path) != dependencies['price_cache']:
            raise RuntimeError('Price-cache dependency changed during execution')
        if not args.no_stage_cache:
            cache.store(key, outputs)
        manifest['stages'][stage].update(cache_key=key, reused=False)
        atomic_json(output/'manifest.json',manifest)
    try:
        progress.phase('freeze manual masters and snapshot hashes')
        for path in (ROOT/'手動_data').glob('master_*.csv'):
            dest=output/'manual_masters'/path.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(path,dest)
        manifest['manual_hashes']={str(p):sha(p) for p in (ROOT/'手動_data').glob('master_*.csv')}
        manifest['snapshot_hashes']={str(p):sha(p) for _,folder in snapshots for p in storage_files(folder)}
        progress.phase('collection audit')
        save(output/'collection_audit.json',audit([path for _,path in snapshots]))
        for (start, _), (end, _) in zip(snapshots[:-1], snapshots[1:]):
            validate_future_window(start, end, requested)
        manifest['label_readiness'] = [label_readiness(source, target, progress, requested or (1, 3, 5, 7))
            for (_,source),(_,target) in zip(snapshots[:-1],snapshots[1:])]
        print(json.dumps({'label_readiness': manifest['label_readiness']}, ensure_ascii=False, indent=2), flush=True)
        if len(snapshots)<2:
            manifest['status']='insufficient_evidence'
            manifest['reason']='Need two snapshots after the model training cutoff'
        elif args.check:
            progress.phase('preflight: normalized input copies', len(snapshots))
            manifest['normalized_inputs'] = [str(prepare_snapshot(path, output/'inputs'/str(i)))
                                            for i,(_,path) in enumerate(snapshots)]
            progress.update(len(snapshots), force=True)
            manifest['status']='checked'
        else:
            progress.phase('normalized input copies', len(snapshots))
            staged = [(end,prepare_snapshot(path, output/'inputs'/str(i)))
                      for i,(end,path) in enumerate(snapshots)]
            progress.update(len(snapshots), force=True)
            for i,((_,source),(_,target)) in enumerate(zip(staged[:-1],staged[1:])):
                pair=output/(snapshots[i][1].name+'__'+snapshots[i+1][1].name)
                pair.mkdir()
                if args.prepare:
                    for snapshot in [source,target]:
                        execute(BASE/'semantic_data_builder/extract_semantic_json.py','--data-dir',snapshot)
                # Both snapshots share one cache, but quality is measured on
                # each input population before expensive downstream inference.
                execute(BASE/'semantic_data_builder/quality.py', '--data-dir', source, '--data-dir', target)
                prices=pair/'fair_prices.csv'
                cached(f'pair {i}: Model16 prices', BASE/'model16_price_bridge/build_fair_price_cache.py',
                       [prices,prices.with_suffix('.report.json')], '--data-dir',source,'--output',prices)
                for kind in ['demand','alternative']:
                    prediction = pair/(kind+'_all.csv')
                    cached(f'pair {i}: {kind}', HERE/'snapshot_worker.py',
                           [prediction,prediction.with_suffix('.audit.json')],
                           '--kind',kind,'--source',source,'--target',target,'--prices',prices,'--output',prediction,
                           *(['--allow-cutoff-origin'] if args.allow_cutoff_origin else []),
                           *(['--horizons', *map(str, requested)] if requested else []))
                manifest['pairs'].append(str(pair))
            execute(HERE/'strict_summary.py','--folder',output, stage='summary and buy-policy evidence')
            manifest['status']='completed'
        if any(sha(ROOT/name)!=value for name,value in hashes.items()):
            raise RuntimeError('Model changed during evaluation')
        if any(sha(Path(name))!=value for name,value in manifest['manual_hashes'].items()):
            raise RuntimeError('Manual metadata changed during evaluation')
        if any(sha(Path(name))!=value for name,value in manifest['snapshot_hashes'].items()):
            raise RuntimeError('Snapshot changed during evaluation')
        progress.finish()
    except BaseException as error:
        manifest.update(status='cancelled' if isinstance(error, KeyboardInterrupt) else 'failed',error=str(error))
        if manifest.get('current_stage') in manifest['stages']:
            manifest['stages'][manifest['current_stage']]['status'] = manifest['status']
        progress.fail(error)
        raise
    finally:
        atomic_json(output/'manifest.json',manifest)
    if manifest['status']=='completed':
        atomic_json(HERE/'artifacts/latest.json',{'folder':str(output)})
    print(json.dumps({'status':manifest['status'],'results':str(output)},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
