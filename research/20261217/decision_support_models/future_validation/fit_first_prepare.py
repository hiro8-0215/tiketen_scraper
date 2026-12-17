"""Prepare verified source-time cohorts directly, without an evaluation prerequisite."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import joblib
import pandas as pd
from fit_first_common import HORIZONS
from demand_observations import LABEL_VERSION
from prepare_retraining import physical_cohorts, verify_inputs
from snapshot_inputs import prepare_snapshot, pair_identities
from progress import Progress, atomic_json
from stage_process import run_stage
from stage_cache import file_hash

HERE = Path(__file__).resolve().parent
BASE, ROOT = HERE.parent, HERE.parent.parent
sys.path.insert(0, str(ROOT))
from snapshot_storage import storage_files, shared_code_paths


def prepare(sources, target, end, context_hash):
    output = HERE / 'artifacts' / ('fit_first_inputs_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    progress = Progress(output / 'progress.json')
    state = {'schema': 'observed_cohort_v1', 'status': 'running', 'context_hash': context_hash,
             'training_executed': False, 'horizons_days': list(HORIZONS),
             'sources': list(map(str, sources)), 'target': str(target),
             'limitations': ['Real saved source-time features only; no daily backfill.',
                            'Manual metadata is current conditional retrospective information.',
                            'Future identity links are used for labels/groups only.',
                            'Unknown/unmatured outcomes are excluded, not negative.']}
    atomic_json(output / 'manifest.json', state)
    prefix = [sys.executable, '-u', '-X', 'utf8']
    try:
        # This is invoked only by the user's --prepare launch, never --check.
        for source in [*sources, target]:
            progress.phase('semantic differences: ' + source.name)
            run_stage(prefix + [str(BASE / 'semantic_data_builder/extract_semantic_json.py'),
                               '--data-dir', str(source), '--batch-size', '8'],
                      BASE / 'semantic_data_builder', output / 'run.log')
        quality = prefix + [str(BASE / 'semantic_data_builder/quality.py')]
        for source in [*sources, target]:
            quality += ['--data-dir', str(source)]
        run_stage(quality, BASE / 'semantic_data_builder', output / 'run.log')
        guards = {}
        for source in [*sources, target]:
            for path in storage_files(source):
                guards[str(path)] = file_hash(path)
        context_paths = [*sorted((ROOT / '手動_data').glob('master_*.csv')),
                         ROOT / 'semantic_feature_data/semantic_features.csv',
                         ROOT / 'semantic_feature_data/semantic_manifest.json',
                         ROOT / 'hybrid_AI_model16/artifacts/model16.joblib']
        context_paths += shared_code_paths()
        for directory in [HERE, BASE / 'model16_price_bridge', BASE / 'semantic_data_builder',
                          BASE / 'demand_state_model', BASE / 'alternative_arrival_model',
                          ROOT / 'hybrid_AI_model16']:
            context_paths.extend(sorted(directory.glob('*.py')))
        guards.update({str(path): file_hash(path) for path in context_paths})
        verify_inputs(guards)
        identities = pair_identities([*sources, target])
        normalized_target = prepare_snapshot(target, output / 'inputs/target')
        parts = {'demand': [], 'alternative': []}
        for i, source in enumerate(sources):
            progress.phase(f'cohort {i+1}/{len(sources)}: {source.name}')
            normalized = prepare_snapshot(source, output / f'inputs/source_{i}')
            prices = output / f'prices_{i}.csv'
            run_stage(prefix + [str(BASE / 'model16_price_bridge/build_fair_price_cache.py'),
                               '--data-dir', str(normalized), '--output', str(prices)],
                      BASE / 'model16_price_bridge', output / 'run.log')
            for kind in parts:
                path = output / f'{kind}_cohort_{i}.joblib'
                run_stage(prefix + [str(HERE / 'snapshot_worker.py'), '--kind', kind,
                                   '--source', str(normalized), '--target', str(normalized_target),
                                   '--prices', str(prices), '--output', str(output / f'{kind}_{i}.csv'),
                                   '--labels-only', '--export-frame', str(path)], HERE, output / 'run.log')
                frame = joblib.load(path)
                frame.attrs = {}
                if frame.empty:
                    raise ValueError(f'{source}: no fresh active source listings for {kind}')
                parts[kind].append(frame)
        frozen = output / 'frozen_context'
        frozen.mkdir()
        frozen_guards = {}
        for path in context_paths:
            destination = frozen / (hashlib.sha256(str(path).encode()).hexdigest()[:12] + '_' + path.name)
            shutil.copy2(path, destination)
            frozen_guards[str(destination)] = file_hash(destination)
        for path in (output / 'inputs').rglob('*'):
            if path.is_file():
                frozen_guards[str(path)] = file_hash(path)
        frozen_guards.update({str(p): file_hash(p) for p in output.glob('prices_*.csv')})
        for kind, frames in parts.items():
            frame = physical_cohorts(pd.concat(frames, ignore_index=True), identities)
            frame.attrs = {'schema': 'observed_cohort_v1', 'kind': kind,
                           'demand_label_version': LABEL_VERSION if kind == 'demand' else None,
                           'no_daily_backfill': True, 'labels_fully_matured_only': True,
                           'observation_cutoff': str(end), 'snapshot_dir': str(output),
                           'manual_metadata': 'current, conditional retrospective'}
            path = output / f'{kind}_observed.joblib'
            joblib.dump(frame, path)
            atomic_json(path.with_suffix('.manifest.json'),
                        {'schema': 'observed_cohort_v1', 'kind': kind, 'frame_sha256': file_hash(path),
                         'input_hashes': frozen_guards, 'original_input_hashes': guards,
                         'limitations': state['limitations']})
        verify_inputs(guards)
        state.update(status='completed', input_hashes=guards)
        progress.finish()
    except BaseException as error:
        state.update(status='failed', error=str(error))
        progress.fail(error)
        raise
    finally:
        atomic_json(output / 'manifest.json', state)
    return output
