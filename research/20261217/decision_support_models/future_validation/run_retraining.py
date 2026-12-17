"""Evidence-gated observed-cohort retraining; never backfill a final master.

New models stay in this run's isolated output folder. Production models and
Model16 are not replaced. Use existing model checkpoints only for identical
verified inputs, code and runtime.
"""
import argparse
from contextlib import contextmanager
from importlib import metadata
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from progress import Progress, atomic_json, process_alive
from stage_cache import file_hash, fingerprint
from stage_process import run_stage

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT))
from snapshot_storage import canonical_hashes, has_master_files, shared_code_paths
ARTIFACTS = HERE / 'artifacts'
START_AT = '2026-09-27 23:22:43'
MODELS = {'demand': 'demand_state_model', 'alternative': 'alternative_arrival_model'}
HORIZONS_DAYS = (1, 3, 5, 7)


def validate_cutoff(end, cutoff_date):
    """A frozen snapshot may end earlier, but never after the chosen JST day."""
    if cutoff_date is None:
        return
    import pandas as pd
    try:
        day = datetime.strptime(cutoff_date, '%Y-%m-%d')
    except ValueError as error:
        raise ValueError('締切日はYYYY-MM-DDで指定してください') from error
    if pd.Timestamp(end) >= pd.Timestamp(day) + pd.Timedelta(days=1):
        raise ValueError(f'学習締切{cutoff_date} JSTより後の結果データです: {end}')


def target_pointer(target):
    return ARTIFACTS / ('retraining_target_' + fingerprint('target', str(Path(target).resolve()))[:16] + '.json')


def validate_minimum_span(start_at, end):
    """Necessary purge/maturity bound, not a substitute for full cohort audits."""
    import pandas as pd
    start, finish = pd.Timestamp(start_at), pd.Timestamp(end)
    if pd.isna(start) or pd.isna(finish):
        raise ValueError('学習入力開始・結果終点の時刻を確定できません')
    insufficient = [h for h in HORIZONS_DAYS
                    if finish <= start + pd.Timedelta(days=2 * h)]
    if insufficient:
        first_possible = start + pd.Timedelta(days=2 * max(HORIZONS_DAYS))
        raise ValueError(
            '全期間の再学習は未開始です。時系列検証に必要な期間が不足しています。'
            f'\n入力開始: {start} JST / 結果終点: {finish} JST'
            f'\n不足する予測期間: {insufficient}日'
            '\n学習ラベルの満了→期間purge→検証ラベルの満了が必要です。'
            f'\n7日を含む場合の必要条件は結果終点が{first_possible} JSTより後であること。'
            'これは最短の必要条件で、独立入力日・全クラス・4fold・共通OOF条件の成立保証ではありません。'
            '\nこれは現方式の内部CVの条件です。10/14の将来検証を1・3・5日に限定する日程とは別です。'
            '7日の最終fit自体に14日分を要求しているわけではありません。内部CV未成立時の学習方式変更は自動では行いません。'
            '\nCSVの再収集や同じローンチの繰り返しでは解消しません。後日の結果と対応する実保存入力・観測証拠を用意してください。')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csv_hashes(folder):
    return canonical_hashes(folder)


def latest_snapshot():
    def key(path):
        parts = path.name.removeprefix('data_').split('_')
        if len(parts) not in {2, 3} or not all(p.isdigit() for p in parts):
            return (-1, -1, -1)
        return tuple(map(int, parts)) if len(parts) == 3 else (2026, *map(int, parts))
    paths = [p for p in (ROOT / 'tiketen_date_data').glob('data_*')
             if p.is_dir() and key(p)[0] >= 0 and has_master_files(p)]
    if not paths:
        raise ValueError('日付付きのデータフォルダがありません')
    return max(paths, key=key).resolve()


def check_target(target):
    evidence = target / 'snapshot_evidence.json'
    missing = []
    if not evidence.is_file():
        missing.append('snapshot_evidence.json（CSV一致・時刻由来の証明）')
    if not any(target.glob('observation_*.jsonl')):
        missing.append('observation_*.jsonl（収集範囲・観測空白の証拠）')
    if not (target / 'arrival_evidence.jsonl').is_file():
        missing.append('arrival_evidence.jsonl（初回出現時の価格・説明）')
    if missing:
        raise ValueError('最新データの学習準備は未完了です。\n対象: ' + str(target)
                         + '\n不足:\n- ' + '\n- '.join(missing)
                         + '\n同じCSV保存版の証拠をimport_evidence.pyで入力コピーへ取り込んでください。'
                         + '\n古い10/1の準備データには自動で戻りません。')
    from snapshot_inputs import load_raw
    from observation import coverage_records, arrival_records
    raw = load_raw(target)  # Validate every imported CSV/evidence hash.
    coverage_records([target])  # Physical JSONL parsing, no skipped failures.
    arrival_records(target)
    return csv_hashes(target), raw.last_observed_at.max()


def select_validation_runs(target_hashes, target_end, start_at, explicit=None):
    """One newest observed outcome per source; at least one matches latest CSVs."""
    import pandas as pd
    paths = explicit or sorted(ARTIFACTS.glob('strict_*'))
    selected = {}
    for path in paths:
        path = Path(path).resolve()
        meta_path = path / 'manifest.json'
        if not meta_path.exists():
            if explicit:
                raise ValueError(f'検証manifestがありません: {path}')
            continue
        meta = read_json(meta_path)
        pairs = meta.get('label_readiness', [])
        if (meta.get('status') != 'completed'
                or meta.get('evaluation_version') != 'snapshot_evidence_v4'
                or len(pairs) != 1):
            if explicit:
                raise ValueError(f'完了済みv4の単一入力対を指定してください: {path}')
            continue
        pair = pairs[0]
        source, target = Path(pair['source']), Path(pair['target'])
        start = pd.Timestamp(pair['prediction_time_jst'])
        if start < pd.Timestamp(start_at):
            if explicit:
                raise ValueError(f'指定開始日より古い入力: {source}')
            continue
        # Runs are accepted only if they still reference the exact saved inputs.
        try:
            guards = meta['snapshot_hashes']
            # A PC empty baseline without its old-history connection is not a
            # certified historical feature source merely because it has IDs.
            check_target(source)
            check_target(target)
            hashes = csv_hashes(target)
            if any(file_hash(Path(p)) != h for p, h in guards.items()):
                raise ValueError('検証後に入力が変更されています')
            from observation import read_snapshot, snapshot_end
            end = snapshot_end(read_snapshot(target))
        except (OSError, ValueError, KeyError) as error:
            if explicit:
                raise ValueError(f'{path}: {error}') from error
            continue
        if end > target_end:
            if explicit:
                raise ValueError('指定した結果日より未来の検証は統合できません')
            continue
        identity = (str(source.resolve()), str(start))
        candidate = (end, str(path), path, hashes == target_hashes)
        if identity not in selected or candidate[:2] > selected[identity][:2]:
            selected[identity] = candidate
    if not selected or not any(item[3] for item in selected.values()):
        raise ValueError('最新CSVと一致する完了済みv4検証がありません。'
                         '\n実保存日のsourceと最新targetで検証を完了し、'
                         '複数の入力日を用意してください。'
                         '\n日付・クラス不足を無視して学習することはありません。')
    return [item[2] for _, item in sorted(selected.items())]


def find_prepared(runs):
    pointer = ARTIFACTS / 'observed_training_latest.json'
    if not pointer.exists():
        return None
    folder = Path(read_json(pointer)['folder'])
    meta_path = folder / 'manifest.json'
    if not meta_path.exists():
        return None
    meta = read_json(meta_path)
    saved = {str(Path(p).resolve()) for p in meta.get('validation_runs', [])}
    wanted = {str(Path(p).resolve()) for p in runs}
    return folder if (meta.get('status') == 'completed' and saved == wanted
                      and tuple(meta.get('horizons_days', [])) == HORIZONS_DAYS) else None


def frame_audit(kind, frame_path, output):
    """Child-only imports of model-local config; no fitting or inference."""
    sys.path.insert(0, str(BASE / MODELS[kind]))
    import pandas as pd
    from observed_training import load_observed_frame
    from modeling import temporal_group_splits
    from config import HORIZONS_DAYS, LGBM_PARAMS
    frame, _, _, report = load_observed_frame(frame_path, require_ready=False)
    report['planned_oof_keys'] = {}
    if report['ok']:
        for horizon in HORIZONS_DAYS:
            column = ('state' if kind == 'demand' else 'alternative') + f'_{horizon}d'
            eligible = frame[frame[column].ge(0)].reset_index(drop=True)
            splits = list(temporal_group_splits(
                eligible[['duplicate_group', 'landmark_at', column]], horizon,
                target=column, min_class_count=int(LGBM_PARAMS['min_child_samples'])))
            keys = set()
            for _, _, indices in splits:
                keys.update((str(row.ticket_id), str(pd.Timestamp(row.landmark_at)))
                            for row in eligible.loc[indices].itertuples())
            report['planned_oof_keys'][str(horizon)] = sorted(keys)
    atomic_json(output, report)


def buy_readiness(reports):
    """Check shared future OOF times before spending time on upstream fits."""
    result = {'ok': True, 'horizons': {}}
    for horizon in map(str, HORIZONS_DAYS):
        a = {tuple(k) for k in reports['demand']['planned_oof_keys'].get(horizon, [])}
        b = {tuple(k) for k in reports['alternative']['planned_oof_keys'].get(horizon, [])}
        shared = a & b
        times = {k[1] for k in shared}
        ok = len(times) >= 5
        result['horizons'][horizon] = {'ok': ok, 'planned_aligned_rows': len(shared),
                                     'planned_landmark_times': len(times)}
        result['ok'] &= ok
    return result


@contextmanager
def training_lock():
    """OS-backed single-writer lock; a killed process releases it automatically."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS / 'retraining.lock').open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            if not stream.read(1):
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError('別の再学習ランナーが実行中です') from error
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError('別の再学習ランナーが実行中です') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def train_stages(model_root):
    prefix = [sys.executable, '-u', '-X', 'utf8']
    specs = []
    for kind, directory in MODELS.items():
        outputs = model_root / directory
        model = 'demand_state.joblib' if kind == 'demand' else 'alternative_arrival.joblib'
        specs.append((kind, BASE / directory / 'train.py',
                      ['--observed-frame', kind + '_observed.joblib'],
                      [outputs / name for name in [model, 'oof_predictions.csv', 'training_report.json']]))
        specs.append((kind + '_evaluate', BASE / directory / 'evaluate.py', [],
                      [outputs / 'evaluation.json', outputs / 'calibration.png']))
    buy = model_root / 'buy_timing_model'
    specs.extend([
        ('buy_inputs', BASE / 'buy_timing_model/prepare_inputs.py', [],
         [buy / 'inputs/demand_oof.csv', buy / 'inputs/alternative_oof.csv']),
        ('buy', BASE / 'buy_timing_model/train_policy.py', [],
         [buy / 'policy.json', buy / 'training_report.json']),
        ('buy_evaluate', BASE / 'buy_timing_model/evaluate.py', [], [buy / 'evaluation.json']),
    ])
    return prefix, specs


def stage_dependencies(name, model_root):
    demand = model_root / 'demand_state_model'
    alternative = model_root / 'alternative_arrival_model'
    buy = model_root / 'buy_timing_model'
    inputs = [buy / 'inputs/demand_oof.csv', buy / 'inputs/alternative_oof.csv']
    paths = {
        'demand_evaluate': [demand / 'oof_predictions.csv'],
        'alternative_evaluate': [alternative / 'oof_predictions.csv', alternative / 'training_report.json'],
        'buy_inputs': [demand / 'oof_predictions.csv', alternative / 'oof_predictions.csv'],
        'buy': inputs,
        'buy_evaluate': inputs + [buy / 'policy.json'],
    }.get(name, [])
    return {str(p): file_hash(p) for p in paths}


def execute_training(prepared, folder, guards, context=None, stage_factory=None):
    model_root = folder / 'models'
    env = dict(os.environ, DECISION_ARTIFACT_ROOT=str(model_root.resolve()),
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    state_path = folder / 'training_state.json'
    state = read_json(state_path) if state_path.exists() else {'stages': {}}
    state.update(status='running', pid=os.getpid(), model_root=str(model_root),
                 observed_dir=str(prepared), production_updated=False,
                 context=context or {}, horizons_days=list(HORIZONS_DAYS))
    atomic_json(state_path, state)
    atomic_json(ARTIFACTS / 'retraining_latest.json', {'folder': str(folder)})
    if context and context.get('training_target'):
        atomic_json(target_pointer(context['training_target']), {'folder': str(folder)})
    progress = Progress(folder / 'training_progress.json')
    try:
        prefix, specs = (stage_factory or train_stages)(model_root)
        for number, (name, script, arguments, outputs) in enumerate(specs, 1):
            if any(file_hash(Path(p)) != h for p, h in guards.items()):
                raise ValueError('学習中に入力またはコードが変更されました。成果物は採用しません')
            saved = state['stages'].get(name, {})
            old = saved.get('outputs', {})
            dependencies = stage_dependencies(name, model_root)
            if (saved.get('status') == 'completed' and saved.get('dependencies', {}) == dependencies
                    and set(old) == {str(p) for p in outputs}
                    and all(p.is_file() and file_hash(p) == old[str(p)] for p in outputs)):
                print(f'[REUSE {number}/{len(specs)}] {name}: 入力・コード・出力hash一致', flush=True)
                continue
            arguments = [str(prepared / a) if a.endswith('_observed.joblib') else a for a in arguments]
            print(f'[工程 {number}/{len(specs)}] {name}', flush=True)
            progress.phase(name)
            state['stages'][name] = {'status': 'running'}
            atomic_json(state_path, state)
            def heartbeat(value):
                state['stages'][name].update(value)
                atomic_json(state_path, state)
                progress.update(0, force=True, child=value)
            run_stage(prefix + [str(script)] + arguments, script.parent,
                      folder / 'run.log', heartbeat, env=env)
            if stage_dependencies(name, model_root) != dependencies:
                raise ValueError(f'{name}: 実行中に上流OOF/方針入力が変更されています')
            if any(not p.is_file() or not p.stat().st_size for p in outputs):
                raise ValueError(f'{name}: 必須出力がありません')
            state['stages'][name] = {'status': 'completed',
                                     'dependencies': dependencies,
                                     'outputs': {str(p): file_hash(p) for p in outputs}}
            atomic_json(state_path, state)
        if any(file_hash(Path(p)) != h for p, h in guards.items()):
            raise ValueError('実行中に入力/コードが変更されています')
        for name, item in state['stages'].items():
            if any(file_hash(Path(p)) != h for p, h in item['outputs'].items()):
                raise ValueError(f'{name}: 完了後に成果物が変更されています')
        state['status'] = 'completed'
        progress.finish()
        print(f'3モデル学習完了。新モデル: {model_root}', flush=True)
        if context and context.get('training_method') == 'group_crossfit_then_full_fit':
            print(completion_scope_message(context), flush=True)
        print('現行モデルと価格Model16は上書きしていません。結果を比較してから採用してください。', flush=True)
    except BaseException as error:
        state.update(status='cancelled' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        progress.fail(error)
        raise
    finally:
        atomic_json(state_path, state)


def completion_scope_message(context):
    horizons = '/'.join(map(str, context.get('horizons_days', HORIZONS_DAYS)))
    cutoff = context.get('outcome_cutoff_jst', '保存版の最終観測時刻')
    return (f'学習締切: {cutoff} JST / 学習期間: {horizons}日。'
            'ここでの結果は学習内のグループ交差診断です。'
            '検証日・検証期間は別の将来検証入口で指定します（この学習処理では固定しません）。')


def show_results(target=None):
    pointer = target_pointer(target) if target else ARTIFACTS / 'retraining_latest.json'
    if not pointer.exists():
        raise ValueError('新しい再学習の実行履歴はまだありません')
    folder = Path(read_json(pointer)['folder'])
    state = read_json(folder / 'training_state.json')
    if target and state.get('context', {}).get('training_target') != str(Path(target).resolve()):
        raise ValueError('指定した学習締切版の結果ではありません')
    print(f'状態: {state["status"]}; PID生存: {process_alive(state.get("pid"))}; 保存先: {folder}')
    print('学習条件: ' + json.dumps(state.get('context', {}), ensure_ascii=False))
    if state['status'] != 'completed':
        for name, item in state['stages'].items():
            print(f'  {name}: {item["status"]}')
        if state.get('error'):
            print(state['error'])
        return
    for directory in [*MODELS.values(), 'buy_timing_model']:
        path = folder / 'models' / directory / 'evaluation.json'
        print(directory + ': ' + json.dumps(read_json(path), ensure_ascii=False))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='No generation, inference, or fitting')
    mode.add_argument('--prepare', action='store_true', help='Prepare verified cohorts, then train')
    mode.add_argument('--prepare-only', action='store_true', help='Prepare semantic/price inputs and audit labels, never fit decision models')
    mode.add_argument('--results', action='store_true')
    parser.add_argument('--data-dir', type=Path, help='Target snapshot; default latest data_*')
    parser.add_argument('--validation-run', type=Path, action='append')
    parser.add_argument('--start-at', default=START_AT)
    parser.add_argument('--cutoff-date', help='Latest allowed outcome date, YYYY-MM-DD JST; never truncate a later CSV')
    parser.add_argument('--fit-first', action='store_true', help='Group crossfit and full fit; evaluate future time periods separately')
    parser.add_argument('--audit-kind', choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument('--frame', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--audit-output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.prepare_only:
        if not args.fit_first:
            parser.error('--prepare-only requires --fit-first')
        args.prepare = True
    if args.audit_kind:
        frame_audit(args.audit_kind, args.frame, args.audit_output)
        return 0
    if args.results:
        show_results(args.data_dir)
        return 0
    target = (args.data_dir or latest_snapshot()).resolve()
    print(f'結果データ: {target}\n学習入力開始: {args.start_at} JST\n価格Model16: 保存モデルを利用、再学習しません', flush=True)
    print(f'予測期間: {HORIZONS_DAYS}日; 学習締切日: {args.cutoff_date or "保存版の最終観測時刻"} JST', flush=True)
    target_hashes, end = check_target(target)
    validate_cutoff(end, args.cutoff_date)
    if args.fit_first:
        from fit_first_runner import run_fit_first
        return run_fit_first(args, target, target_hashes, end)
    validate_minimum_span(args.start_at, end)
    context = {'training_target': str(target), 'outcome_cutoff_jst': str(end),
               'cutoff_date': args.cutoff_date, 'start_at_jst': args.start_at,
               'horizons_days': list(HORIZONS_DAYS)}
    runs = select_validation_runs(target_hashes, end, args.start_at, args.validation_run)
    print(f'統合する検証済み観測入力: {len(runs)}対（独立日数・学習可否はpurge後に別途判定）', flush=True)
    with training_lock():
        prepared = find_prepared(runs)
        if prepared is None:
            if not args.prepare:
                raise ValueError('指定入力の1・3・5・7日再学習準備がありません。同じデータ指定の[1 一括学習]で準備してください')
            log = ARTIFACTS / 'retraining_prepare.log'
            command = [sys.executable, '-u', '-X', 'utf8', str(HERE / 'prepare_retraining.py')]
            for run in runs:
                command += ['--validation-run', str(run)]
            run_stage(command, HERE, log)
            prepared = find_prepared(runs)
            if prepared is None:
                raise ValueError('入力準備の完了を確認できません')
        guards = {}
        for kind in MODELS:
            frame = prepared / f'{kind}_observed.joblib'
            meta_path = frame.with_suffix('.manifest.json')
            meta = read_json(meta_path)
            guards.update(meta['input_hashes'])
            guards[str(frame)] = meta['frame_sha256']
            guards[str(meta_path)] = file_hash(meta_path)
        for directory in [HERE, *(BASE / d for d in MODELS.values()), BASE / 'buy_timing_model']:
            guards.update({str(p): file_hash(p) for p in directory.glob('*.py')})
        guards.update({str(p): file_hash(p) for p in shared_code_paths()})
        if any(file_hash(Path(p)) != h for p, h in guards.items()):
            raise ValueError('準備済み入力のhashが一致しません')
        versions = {'python': sys.version, 'executable': sys.executable}
        for package in ['numpy', 'pandas', 'joblib', 'scikit-learn', 'lightgbm']:
            versions[package] = metadata.version(package)
        folder = ARTIFACTS / ('retraining_' + fingerprint('observed_refit', {'files': guards, 'runtime': versions,
                                                                         'context': context})[:24])
        folder.mkdir(parents=True, exist_ok=True)
        reports = {}
        for kind in MODELS:
            output = folder / f'{kind}_readiness.json'
            run_stage([sys.executable, '-u', '-X', 'utf8', str(Path(__file__).resolve()),
                       '--audit-kind', kind, '--frame', str(prepared / f'{kind}_observed.joblib'),
                       '--audit-output', str(output)], HERE, folder / 'check.log')
            reports[kind] = read_json(output)
            for h, item in reports[kind]['horizons'].items():
                print(f'{kind} {h}日: rows={item.get("rows",0)}, 独立予測日={item.get("independent_prediction_days",0)}, '
                      f'classes={item.get("unique_tickets_per_class",{})}, ok={item["ok"]}; {item.get("reason", "")}', flush=True)
        upstream_ok = all(report['ok'] for report in reports.values())
        buy = buy_readiness(reports) if upstream_ok else {'ok': False, 'reason': '上流の時系列学習条件が不足'}
        atomic_json(folder / 'readiness.json', {'upstream_ok': upstream_ok, 'buy': buy, 'training_executed': False})
        if not upstream_ok or not buy['ok']:
            raise ValueError(f'学習は開始していません。成熟クラス・独立入力日・共通OOF日時の条件不足です。\n詳細: {folder / "readiness.json"}\n{json.dumps(buy, ensure_ascii=False)}')
        if args.check:
            print('事前確認OK。学習・推論・生成は行っていません。', flush=True)
            return 0
        execute_training(prepared, folder, guards, context=context)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyError, metadata.PackageNotFoundError) as error:
        print('[未完了] ' + str(error), file=sys.stderr, flush=True)
        raise SystemExit(2)
