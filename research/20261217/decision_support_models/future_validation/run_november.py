"""Explicit November launch workflow: Nov 4 training, Nov 11 held-out outcomes.

Only the user starts compute/network stages. Check/progress/results never fit.
All models remain isolated; a completed stage is reused only with output hashes.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from importlib import metadata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from progress import atomic_json, process_alive
from stage_cache import file_hash, fingerprint
from stage_process import run_stage
from snapshot_storage import storage_files, canonical_hashes
from evaluation_scope import completed_model_root, validate_future_window
from run_retraining import check_target, read_json

TRAIN = ROOT/'tiketen_date_data/data_11_4'
RAW_TARGET = ROOT/'tiketen_date_data/data_11_11'
TARGET = HERE/'inputs/data_11_11_verified'
OLD_TARGET = HERE/'inputs/data_10_15_verified'
ARTIFACTS = HERE/'artifacts'
LATEST = ARTIFACTS/'november_latest.json'
ACTIVE = ARTIFACTS/'november_active.json'
HORIZONS = (1, 3, 5, 7)
PLAN_VERSION = 'november_local_csv_v2'
PREFIX = [sys.executable, '-u', '-X', 'utf8']


def evidence_missing(folder):
    missing = [n for n in ['snapshot_evidence.json', 'arrival_evidence.jsonl'] if not (folder/n).is_file()]
    if not any(folder.glob('observation_*.jsonl')):
        missing.append('observation_*.jsonl')
    return missing


def check():
    """Small read-only inventory. This is not the expensive cohort audit."""
    local_target = local_outcome_folder()
    value = {'training_executed': False, 'inference_executed': False, 'network_executed': False,
             'training_target': str(TRAIN), 'evaluation_target': str(TARGET),
             'raw_target': str(RAW_TARGET), 'horizons': HORIZONS,
             'missing_training_evidence': evidence_missing(TRAIN),
             'missing_evaluation_evidence': evidence_missing(local_target or TARGET),
             'training_requires_future_evidence': False,
             'local_evaluation_ready': local_target is not None,
             'raw_target_present': RAW_TARGET.is_dir(),
             'free_disk_gib': round(shutil.disk_usage(ROOT).free/1024**3, 2),
             'cohort_class_readiness': '準備専用の全特徴監査で確認。未認定。',
             'automatic_github_fetch': False,
             'next': '[33 11月11日検証][5 一括実行・再開] ローカルCSV学習 → 用意済み資料で検証'}
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
    return value


@contextmanager
def workflow_lock():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS/'november.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            if stream.seek(0, 2) == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError('11月専用ランナーが実行中です。二重起動しないでください。') from error
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError('11月専用ランナーが実行中です。') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run_evidence(ref=None):
    state_path = ARTIFACTS/'november_evidence.json'
    value = {'status': 'running', 'pid': os.getpid(), 'stage': 'exact Git evidence',
             'training_executed': False, 'source': str(RAW_TARGET), 'output': str(TARGET),
             'log': str(ARTIFACTS/'november_evidence.log')}
    atomic_json(ACTIVE, {'state': str(state_path)})
    atomic_json(state_path, value)
    command = PREFIX + [str(HERE/'github_snapshot_evidence.py'), '--source-dir', str(RAW_TARGET),
                        '--output-dir', str(TARGET), '--snapshot-date', '2026-11-11']
    if ref:
        command += ['--ref', ref]
    def heartbeat(child):
        value['child'] = child
        atomic_json(state_path, value)
    try:
        run_stage(command, HERE, ARTIFACTS/'november_evidence.log', heartbeat)
        value['status'] = 'completed'
    except BaseException as error:
        value.update(status='cancelled' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        atomic_json(state_path, value)


def local_outcome_folder():
    for folder in (TARGET, RAW_TARGET):
        if folder.is_dir() and not evidence_missing(folder):
            return folder
    return None


def verify_inputs(require_outcomes=False):
    """Use existing local inputs; held-out evidence never gates model fitting."""
    print('[ローカル確認] 11/4の既存学習入力', flush=True)
    _, start = check_target(TRAIN)
    if str(start)[:10] != '2026-11-04':
        raise ValueError('学習入力の実観測終点が11/4と異なります。')
    if not require_outcomes:
        return str(start), None
    target = local_outcome_folder()
    if target is None:
        raise ValueError('11/11のローカル検証資料が不足しています。学習と分離し、GitHubへ自動接続しません。')
    print('[ローカル確認] 11/11の用意済み検証入力', flush=True)
    hashes, end = check_target(target)
    if hashes != canonical_hashes(RAW_TARGET):
        raise ValueError('隔離入力と指定11/11原本が一致しません。別版を混ぜず停止します。')
    if str(start)[:10] != '2026-11-04' or str(end)[:10] != '2026-11-11':
        raise ValueError('実観測終点が指定日付と異なります。日付・時刻由来を確認してください。')
    validate_future_window(start, end, HORIZONS)
    return str(start), str(end)


def immutable_guards():
    paths = [*storage_files(TRAIN), *(storage_files(RAW_TARGET) if RAW_TARGET.is_dir() else []),
             *sorted((ROOT/'手動_data').glob('master_*.csv')),
             ROOT/'hybrid_AI_model16/artifacts/model16.joblib',
             ROOT/'hybrid_AI_model16/artifacts/incremental_baseline.json',
             ROOT/'snapshot_storage.py', ROOT/'drive_backup_parts.py']
    old = completed_model_root(OLD_TARGET)
    for directory in [HERE, ROOT/'decision_support_models/demand_state_model',
                      ROOT/'decision_support_models/alternative_arrival_model',
                      ROOT/'decision_support_models/buy_timing_model',
                      ROOT/'decision_support_models/semantic_data_builder',
                      ROOT/'decision_support_models/model16_price_bridge',
                      ROOT/'hybrid_AI_model16', ROOT/'hybrid_AI_model15']:
        paths += sorted(directory.glob('*.py'))
    for path in old.rglob('*'):
        if path.is_file() and path.name in {'demand_state.joblib', 'alternative_arrival.joblib', 'policy.json', 'training_report.json'}:
            paths.append(path)
    paths = sorted(set(p.resolve() for p in paths))
    result = {}
    for i, path in enumerate(paths, 1):
        if i == 1 or i % 30 == 0 or i == len(paths):
            print(f'[依存固定] {i}/{len(paths)}', flush=True)
        result[str(path)] = file_hash(path)
    return result


def require_unchanged(guards):
    changed = [p for p, h in guards.items() if not Path(p).is_file() or file_hash(Path(p)) != h]
    if changed:
        raise ValueError('固定入力・コード・手動値・基準モデルが変わりました: ' + ', '.join(changed[:5]))


def run_folder(guards, start, end):
    versions = {name: metadata.version(name) for name in ['numpy', 'pandas', 'joblib', 'scikit-learn', 'lightgbm', 'catboost']}
    key = fingerprint(PLAN_VERSION, {'inputs': guards, 'python': sys.version, 'executable': sys.executable,
                                    'libraries': versions, 'start': start, 'horizons': HORIZONS})[:24]
    folder = ARTIFACTS/('november_' + key)
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder/'state.json'
    state = (read_json(state_path) if state_path.exists() else
             {'plan_version': PLAN_VERSION, 'training_target': str(TRAIN), 'evaluation_target': str(TARGET),
              'source_time_jst': start, 'outcome_end_jst': end, 'horizons': list(HORIZONS),
              'guards': guards, 'stages': {}, 'production_updated': False})
    state.update(pid=os.getpid(), status='running')
    state.pop('error', None)
    atomic_json(state_path, state)
    atomic_json(LATEST, {'folder': str(folder)})
    atomic_json(ACTIVE, {'state': str(state_path)})
    return folder, state


def stage_complete(stage):
    outputs = stage.get('outputs', {})
    return stage.get('status') == 'completed' and bool(outputs) and all(
        Path(p).is_file() and file_hash(Path(p)) == h for p, h in outputs.items())


def training_command(prepare_only=False):
    return PREFIX + [str(HERE/'run_retraining.py'), '--prepare-only' if prepare_only else '--prepare',
                     '--fit-first', '--data-dir', str(TRAIN), '--cutoff-date', '2026-11-04']


def validation_command(output, model_root, boundary=False, target=None):
    command = PREFIX + [str(HERE/'run.py'), '--prepare', '--model-root', str(model_root),
                        '--source-dir', str(TRAIN), '--data-dir', str(target or TARGET), '--horizons', *map(str, HORIZONS),
                        '--output-dir', str(output)]
    if boundary:
        command += ['--allow-cutoff-origin']
    return command


def execute_stage(folder, state, name, command, collect):
    previous = state['stages'].get(name, {})
    if stage_complete(previous):
        print(f'[SKIP] {name}: 完了成果物のhash一致', flush=True)
        return
    state['current_stage'] = name
    state['stages'][name] = {'status': 'running', 'command': command}
    if '--output-dir' in command:
        state['stages'][name]['result_folder'] = command[command.index('--output-dir')+1]
    atomic_json(folder/'state.json', state)
    def heartbeat(child):
        state['stages'][name]['child'] = child
        atomic_json(folder/'state.json', state)
    try:
        run_stage(command, HERE, folder/'run.log', heartbeat)
        outputs = collect()
        if not outputs:
            raise ValueError('工程が出力を残していません: ' + name)
        state['stages'][name].update(status='completed', outputs={str(p): file_hash(p) for p in outputs})
    except BaseException as error:
        state['stages'][name].update(status='cancelled' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        atomic_json(folder/'state.json', state)


def trained_outputs(state):
    model_root = completed_model_root(TRAIN)
    state['candidate_model_root'] = str(model_root)
    training = read_json(model_root.parent/'training_state.json')
    return [Path(p) for stage in training['stages'].values() for p in stage['outputs']]


def validation_outputs(output, expected_root):
    meta = read_json(output/'manifest.json')
    if (meta.get('status') != 'completed' or meta.get('model_root') != str(expected_root)
            or meta.get('evaluation_horizons_days') != list(HORIZONS)):
        raise ValueError('指定モデル/4期間の検証は未完了です: ' + str(output))
    return [output/'manifest.json', output/'strict_report.json', output/'demand_predictions.csv',
            output/'alternative_predictions.csv', *[output/Path(pair).name/f'{kind}_all.csv'
                                                   for pair in meta['pairs'] for kind in ['demand', 'alternative']]]


def paired_summary(folder, state):
    import pandas as pd
    results = {}
    for name in ['existing', 'candidate']:
        output = Path(state['stages'][name]['result_folder'])
        results[name] = read_json(output/'strict_report.json')
    # Reject comparisons with shifted identities, horizons, or true labels.
    for kind, label in [('demand', 'true_state'), ('alternative', 'true_alternative')]:
        frames = []
        for name in ['existing', 'candidate']:
            meta = read_json(Path(state['stages'][name]['result_folder'])/'manifest.json')
            cols = ['ticket_id', 'landmark_at', 'horizon_days', label]
            f = pd.concat([pd.read_csv(Path(pair)/f'{kind}_all.csv', dtype=str)[cols] for pair in meta['pairs']], ignore_index=True)
            if f[cols[:3]].isna().any().any() or f.duplicated(cols[:3]).any():
                raise ValueError('検証行のキー欠損・重複があります: ' + kind)
            frames.append(f.sort_values(cols[:3]).reset_index(drop=True))
        if not frames[0].equals(frames[1]):
            raise ValueError('既存/新候補の母集団・正解ラベルが不一致です: ' + kind)
    report = {'status': 'completed', 'training_target': str(TRAIN), 'source_time_jst': state['source_time_jst'],
              'outcome_end_jst': state['outcome_end_jst'], 'horizons': list(HORIZONS),
              'paired_rows_and_labels_identical': True, 'production_updated': False,
              'limitations': ['Retrospective saved-snapshot comparison, not a live issued prediction.',
                              'Unknown labels remain unknown; single-class horizons are not complete evaluations.',
                              'Buy timing uses a fixed-penalty proxy, not realized purchase profit.'],
              'results': results}
    atomic_json(folder/'comparison.json', report)
    state['comparison'] = str(folder/'comparison.json')
    state['comparison_sha256'] = file_hash(folder/'comparison.json')
    return report


def display_report(report):
    print('11/4学習締切 → 11/11結果・1/3/5/7日。採用/上書きは行っていません。', flush=True)
    for name, result in report['results'].items():
        print('\n' + name)
        for kind, section in result.get('models', {}).items():
            for h, row in section.get('horizons', {}).items():
                m = row.get('metrics', {})
                print(f'  {kind} {h}日: n={row.get("labelled_rows")}, unknown={row.get("unknown_rows")}, '
                      f'accuracy={m.get("accuracy")}, logloss={m.get("log_loss")}, '
                      f'scope={row.get("assessment_status")}')
        buy = result.get('buy_timing', {})
        if buy.get('profiles'):
            for profile, rows in buy['profiles'].items():
                for h, row in rows.items():
                    print(f'  buy {profile} {h}日: n={row.get("rows")}, '
                          f'proxy_yen={row.get("mean_regret_yen")}, '
                          f'always_wait={row.get("always_wait",{}).get("mean_regret_yen")}, '
                          f'status={row.get("status","evaluated")}')
        else:
            print('  buy_timing: ' + json.dumps(buy, ensure_ascii=False))


def view(progress=False):
    if progress:
        if not ACTIVE.exists():
            print('11月専用実行はまだ起動していません。'); return
        path = Path(read_json(ACTIVE)['state'])
        value = read_json(path)
        log = Path(value.get('log', path.parent/'run.log'))
        tail = ''
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size-8192))
                tail = '\n'.join(stream.read().decode('utf-8', errors='replace').splitlines()[-12:])
        print(json.dumps({'state_file': str(path), 'process_alive_now': process_alive(value.get('pid')),
                          'saved_status': value.get('status'), 'current_stage': value.get('current_stage', value.get('stage')),
                          'stages': value.get('stages'), 'child': value.get('child', value.get('preparation_child')), 'error': value.get('error'),
                          'log_tail': tail,
                          'note': '工程とchild heartbeatは稼働情報。log_tailの処理件数・時刻も併せて確認。'}, ensure_ascii=False, indent=2))
        return
    if not LATEST.exists():
        print('11月専用実行の結果はまだありません。過去の別日結果は表示しません。'); return
    folder = Path(read_json(LATEST)['folder'])
    state = read_json(folder/'state.json')
    if state.get('status') != 'completed' or not state.get('comparison'):
        if state.get('status') == 'trained_validation_pending':
            if not stage_complete(state['stages'].get('train', {})):
                raise ValueError('保存された学習成果物が変更・欠落しています。')
            print('学習は完了しています。11/11の比較検証はローカル資料不足で未実施です。')
            print('学習モデル: ' + state['candidate_model_root'])
            print('保存先: ' + str(folder)); return
        print('比較検証は未完了です: ' + state.get('status', 'unknown'))
        print('保存先: ' + str(folder)); return
    for name in ['train', 'existing', 'candidate']:
        if not stage_complete(state['stages'].get(name, {})):
            raise ValueError('完了成果物が変更・欠落しています: ' + name)
    if file_hash(Path(state['comparison'])) != state.get('comparison_sha256'):
        raise ValueError('比較レポートが変更されています。元結果を確認してください。')
    display_report(read_json(Path(state['comparison'])))
    print('比較レポート: ' + state['comparison'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=['check', 'evidence', 'prepare', 'train', 'validate', 'all', 'progress', 'results'], default='check')
    parser.add_argument('--ref', help='Optional exact Git ref for the separately requested evidence action only')
    args = parser.parse_args(argv)
    if args.action == 'check':
        check(); return 0
    if args.action in {'progress', 'results'}:
        view(args.action == 'progress'); return 0
    with workflow_lock():
        print(f'[開始] action={args.action}; 学習締切=11/4, 検証結果=11/11, 期間=1/3/5/7日', flush=True)
        if args.action == 'evidence':
            run_evidence(args.ref); return 0
        # Preserve the established local training route. No automatic GitHub
        # history scan, and no requirement to prepare future labels before fit.
        start, end = verify_inputs()
        print(f'固定入力: {TRAIN}\n結果: {TARGET}\n予測期間: {HORIZONS}', flush=True)
        guards = immutable_guards()
        folder, state = run_folder(guards, start, end)
        try:
            if args.action == 'prepare':
                state['current_stage'] = 'preparation_only'
                atomic_json(folder/'state.json', state)
                def preparation_heartbeat(child):
                    state['preparation_child'] = child
                    atomic_json(folder/'state.json', state)
                run_stage(training_command(True), HERE, folder/'run.log', preparation_heartbeat)
                state['status'] = ('completed' if state.get('comparison') and all(
                    stage_complete(state['stages'].get(k, {})) for k in ['train', 'existing', 'candidate'])
                    else 'prepared_not_trained')
            else:
                if args.action in {'train', 'all'}:
                    execute_stage(folder, state, 'train', training_command(), lambda: trained_outputs(state))
                elif not stage_complete(state['stages'].get('train', {})):
                    raise ValueError('この固定入力の学習が未完了です。[33][3 学習] または [5 一括実行] を先に実行してください。')
                if args.action in {'validate', 'all'}:
                    target = local_outcome_folder()
                    if target is None:
                        state.update(status='trained_validation_pending',
                                     validation_pending_reason='11/11のローカル検証資料が不足。GitHub自動取得は行わない。')
                        print('学習は完了・保持しています。11/11の比較検証は資料不足のため未実施です。'
                              'GitHub取得は起動しません。', flush=True)
                        require_unchanged(guards)
                        return 0
                    _, end = verify_inputs(require_outcomes=True)
                    evidence_guards = {str(p.resolve()): file_hash(p) for p in storage_files(target)}
                    if state.get('evaluation_input_hashes') not in (None, evidence_guards):
                        # Keep trained weights and previous result directories.
                        # Recompute only evaluations affected by local evidence.
                        for name in ['existing', 'candidate']:
                            state['stages'].pop(name, None)
                        state.pop('comparison', None)
                        state.pop('comparison_sha256', None)
                    state.update(outcome_end_jst=end, evaluation_target=str(target),
                                 evaluation_input_hashes=evidence_guards)
                    candidate_root = Path(state['candidate_model_root'])
                    if completed_model_root(TRAIN) != candidate_root:
                        raise ValueError('今回の新モデル束縛が変わりました。別モデルへ自動で戻りません。')
                    for name, model_root, boundary in [('existing', completed_model_root(OLD_TARGET), False),
                                                       ('candidate', candidate_root, True)]:
                        if stage_complete(state['stages'].get(name, {})):
                            print('[SKIP] ' + name + ': 検証成果物hash一致', flush=True); continue
                        output = folder/(name + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
                        execute_stage(folder, state, name, validation_command(output, model_root, boundary, target),
                                      lambda o=output, m=model_root: validation_outputs(o, m))
                        state['stages'][name]['result_folder'] = str(output)
                        atomic_json(folder/'state.json', state)
                    report = paired_summary(folder, state)
                    display_report(report)
                    state['status'] = 'completed'
                    require_unchanged(evidence_guards)
                else:
                    state['status'] = ('completed' if state.get('comparison') and all(
                        stage_complete(state['stages'].get(k, {})) for k in ['existing', 'candidate'])
                        else 'trained_not_validated')
            require_unchanged(guards)
        except BaseException as error:
            state.update(status='cancelled' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
            raise
        finally:
            atomic_json(folder/'state.json', state)
        print(f'状態: {state["status"]}\n保存先: {folder}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as error:
        print('実行は未完了です: ' + str(error), file=sys.stderr, flush=True)
        raise SystemExit(2)
