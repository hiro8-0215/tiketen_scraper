"""Train all mature 1/3/5/7d outcomes; test 1/3/5d on a later period separately."""
from importlib import metadata
from pathlib import Path
import sys
import pandas as pd
from fit_first_common import HORIZONS, METHOD, aligned_audit
from progress import atomic_json
from stage_cache import file_hash, fingerprint
from stage_process import run_stage

HERE = Path(__file__).resolve().parent
BASE, ROOT = HERE.parent, HERE.parent.parent
sys.path.insert(0, str(ROOT))
from snapshot_storage import storage_files, shared_code_paths


def snapshot_guards(folder):
    return {str(p.resolve()): file_hash(p) for p in storage_files(folder)}


def discover_sources(target, start_at, end):
    from run_retraining import check_target
    candidates = sorted((ROOT / 'tiketen_date_data').glob('data_*')) + sorted((HERE / 'inputs').glob('*'))
    sources, seen, rejected = [], set(), []
    for folder in candidates:
        if not folder.is_dir() or folder.resolve() == target.resolve() or not (folder / 'snapshot_evidence.json').is_file():
            continue
        try:
            hashes, moment = check_target(folder)
            if not (pd.Timestamp(start_at) <= moment and moment + pd.Timedelta(days=min(HORIZONS)) <= end):
                continue
            key = fingerprint('source_snapshot', hashes)
            if key in seen:
                continue
            # A second saved copy of the same source time is not a second cohort.
            if any(time == moment for _, time in sources):
                raise ValueError('Different saved snapshots share a prediction timestamp')
            seen.add(key)
            sources.append((folder.resolve(), moment))
        except (ValueError, OSError, KeyError) as error:
            rejected.append({'folder': str(folder), 'reason': str(error)})
    sources.sort(key=lambda pair: pair[1])
    if not sources or not any(moment + pd.Timedelta(days=max(HORIZONS)) <= end for _, moment in sources):
        raise ValueError('7日結果が満了した、証拠付き実保存入力が必要です。古い入力を最新CSVから逆算しません。')
    return sources, rejected


def fit_stages(root):
    prefix, specs = [sys.executable, '-u', '-X', 'utf8'], []
    for kind, directory in [('demand', 'demand_state_model'), ('alternative', 'alternative_arrival_model')]:
        model = 'demand_state.joblib' if kind == 'demand' else 'alternative_arrival.joblib'
        specs.append((kind, HERE / 'fit_first_worker.py', ['--kind', kind, '--frame', f'{kind}_observed.joblib'],
                      [root / directory / name for name in [model, 'oof_predictions.csv', 'training_report.json', 'evaluation.json']]))
    buy = root / 'buy_timing_model'
    specs += [('buy_inputs', BASE / 'buy_timing_model/prepare_inputs.py', [],
               [buy / 'inputs/demand_oof.csv', buy / 'inputs/alternative_oof.csv']),
              ('buy', HERE / 'fit_first_worker.py', ['--kind', 'buy'],
               [buy / name for name in ['policy.json', 'training_report.json', 'evaluation.json']])]
    return prefix, specs


def run_fit_first(args, target, target_hashes, end):
    from run_retraining import (ARTIFACTS, MODELS, training_lock, read_json, execute_training)
    sources, rejected = discover_sources(target, args.start_at, end)
    plan = {'training_target': str(target), 'outcome_cutoff_jst': str(end),
            'cutoff_date': args.cutoff_date, 'start_at_jst': args.start_at,
            'training_method': METHOD, 'horizons_days': list(HORIZONS),
            'future_evaluation_horizons_days': list(HORIZONS),
            'source_times': [{'folder': str(p), 'prediction_time_jst': str(t)} for p, t in sources]}
    print('学習方式: 実保存入力 → グループ交差予測 → 全成熟データfit。将来検証は別工程。', flush=True)
    for item in plan['source_times']:
        print('  入力: ' + item['folder'] + ' / ' + item['prediction_time_jst'], flush=True)
    # Recheck all originals before preparing/reusing; include manual versions,
    # extraction code, Model16 and semantic cache to avoid stale features.
    paths = [ROOT / 'hybrid_AI_model16/artifacts/model16.joblib',
             ROOT / 'semantic_feature_data/semantic_features.csv',
             ROOT / 'semantic_feature_data/semantic_manifest.json']
    paths += sorted((ROOT / '手動_data').glob('master_*.csv'))
    paths += shared_code_paths()
    for directory in [HERE, *(BASE / d for d in MODELS.values()), BASE / 'buy_timing_model',
                      BASE / 'semantic_data_builder', BASE / 'model16_price_bridge', ROOT / 'hybrid_AI_model16']:
        paths += sorted(directory.glob('*.py'))
    guards = {str(path.resolve()): file_hash(path) for path in paths}
    guards.update(snapshot_guards(target))
    for source, _ in sources:
        guards.update(snapshot_guards(source))
    key = fingerprint('fit_first_inputs', {'plan': plan, 'guards': guards})
    pointer = ARTIFACTS / ('fit_first_prepared_' + key[:24] + '.json')
    with training_lock():
        prepared = Path(read_json(pointer)['folder']) if pointer.exists() else None
        if prepared is None:
            if args.check:
                report = {**plan, 'training_executed': False, 'source_evidence_checked': True,
                          'preparation_status': 'not_generated', 'cohort_class_readiness': 'not_checked_until_preparation',
                          'ignored_sources': rejected}
                atomic_json(ARTIFACTS / ('fit_first_plan_' + key[:24] + '.json'), report)
                print('入力証拠・7日満了時刻の確認OK。成熟クラス/共通行は入力準備後に確認します。\n同じ対象の準備専用ローンチで入力生成・ラベル監査を先に行えます。', flush=True)
                return 0
            if not args.prepare:
                raise ValueError('準備済み入力がありません。同じ対象の準備専用または一括学習ローンチを実行してください。')
            from fit_first_prepare import prepare
            prepared = prepare([p for p, _ in sources], target, end, key)
            # Extraction can add to the cache. Record the post-preparation
            # context so a resume reuses successful semantics without a reset.
            guards.update({str(p.resolve()): file_hash(p) for p in paths})
            key = fingerprint('fit_first_inputs', {'plan': plan, 'guards': guards})
            pointer = ARTIFACTS / ('fit_first_prepared_' + key[:24] + '.json')
            atomic_json(pointer, {'folder': str(prepared)})
        if read_json(prepared / 'manifest.json').get('status') != 'completed':
            raise ValueError('入力準備が完了していません。')
        for kind in MODELS:
            path = prepared / f'{kind}_observed.joblib'
            meta = read_json(path.with_suffix('.manifest.json'))
            guards.update(meta['input_hashes'])
            guards.update({str(path): meta['frame_sha256'], str(path.with_suffix('.manifest.json')): file_hash(path.with_suffix('.manifest.json'))})
        if any(file_hash(Path(p)) != h for p, h in guards.items()):
            raise ValueError('準備済み入力またはコードのhashが一致しません')
        versions = {p: metadata.version(p) for p in ['numpy', 'pandas', 'joblib', 'scikit-learn', 'lightgbm']}
        versions.update(python=sys.version, executable=sys.executable)
        folder = ARTIFACTS / ('fit_first_training_' + fingerprint(METHOD, {'plan': plan, 'guards': guards, 'runtime': versions})[:24])
        folder.mkdir(parents=True, exist_ok=True)
        reports = {}
        for kind in MODELS:
            output = folder / f'{kind}_readiness.json'
            run_stage([sys.executable, '-u', '-X', 'utf8', str(HERE / 'fit_first_worker.py'), '--kind', kind,
                       '--frame', str(prepared / f'{kind}_observed.joblib'), '--audit-output', str(output)],
                      HERE, folder / 'check.log')
            reports[kind] = read_json(output)
            for h, item in reports[kind]['horizons'].items():
                print(f'{kind} {h}日: rows={item.get("rows",0)}, classes={item.get("classes",{})}, ok={item["ok"]}', flush=True)
        aligned = aligned_audit(reports)
        atomic_json(folder / 'readiness.json', {'models': reports, 'aligned_policy_rows': aligned, 'training_executed': False})
        if not all(r['ok'] for r in reports.values()) or not aligned['ok']:
            failures = [f'{kind} {h}日: rows={item.get("rows",0)}, classes={item.get("classes",{})}; {item.get("error","")}'
                        for kind, report in reports.items() for h, item in report['horizons'].items() if not item['ok']]
            if not aligned['ok']:
                failures.append('買い時共通行: ' + str(aligned['rows']))
            raise ValueError('学習前のラベル監査で停止しました（入力準備は完了、学習は未開始）。\n'
                             + '\n'.join(failures) + '\n[27][4 ラベル診断]で観測空白・初回証拠を確認してください。\n詳細: '
                             + str(folder / 'readiness.json'))
        if not args.check and not getattr(args, 'prepare_only', False):
            execute_training(prepared, folder, guards, context=plan, stage_factory=fit_stages)
        else:
            print('全4期間の成熟クラス・グループ分割・買い時共通入力OK（意思決定モデルの学習なし）。', flush=True)
    return 0
