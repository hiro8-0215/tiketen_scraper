"""Explicit future-evaluation scope; never changes fitted training horizons."""
from pathlib import Path

ALLOWED_HORIZONS = (1, 3, 5, 7)


def normalize_horizons(values):
    if values is None:
        return None
    horizons = tuple(sorted(map(int, values)))
    if (not horizons or len(set(horizons)) != len(horizons)
            or not set(horizons).issubset(ALLOWED_HORIZONS)):
        raise ValueError('検証期間は1・3・5・7日の重複しない組合せで指定してください')
    return horizons


def prediction_horizons(payload, requested=None):
    actual = set(map(int, payload['selected_features']))
    horizons = normalize_horizons(requested) or tuple(sorted(actual))
    if not set(horizons).issubset(actual):
        raise ValueError(f'指定検証期間{horizons}の学習済み重みがありません: 実対応={sorted(actual)}')
    for key in ['models', 'temperatures', 'calibrators']:
        if key in payload and any(str(h) not in payload[key] for h in horizons):
            raise ValueError(f'指定検証期間の{key}が欠けています')
    return horizons


def validate_policy_horizons(policy, requested):
    if requested is not None:
        for name, parameters in policy['profiles'].items():
            if not set(map(str, requested)).issubset(parameters):
                raise ValueError(f'買い時方針{name}に指定期間{requested}の学習済み係数がありません')


def completed_model_root(target):
    # Import only here: the legacy/default evaluator need not resolve a refit.
    from run_retraining import target_pointer, read_json
    from stage_cache import file_hash
    pointer = target_pointer(target)
    if not pointer.is_file():
        raise ValueError('指定締切版の新モデルはまだ学習されていません。旧モデルへ自動で戻りません')
    folder = Path(read_json(pointer)['folder'])
    state = read_json(folder / 'training_state.json')
    if (state.get('status') != 'completed'
            or state.get('context', {}).get('training_target') != str(Path(target).resolve())):
        raise ValueError('指定締切版の3モデル学習は未完了です')
    stages = state.get('stages', {})
    required = {'demand', 'alternative', 'buy'}
    if not required.issubset(stages):
        raise ValueError('新モデルの学習工程記録が欠けています')
    for stage in stages.values():
        outputs = stage.get('outputs', {})
        if (stage.get('status') != 'completed' or not outputs
                or any(not Path(p).is_file() or file_hash(Path(p)) != h for p, h in outputs.items())):
            raise ValueError('新モデルの学習成果物が変更・欠落しています')
    return (folder / 'models').resolve()


def validate_future_window(start, end, requested):
    if requested is None:
        return
    import pandas as pd
    required_end = pd.Timestamp(start) + pd.Timedelta(days=max(requested))
    if pd.Timestamp(end) < required_end:
        message = (f'指定した{requested}日検証はまだ満了していません。'
                   f'結果終点{end} / 必要終点{required_end} JST。')
        if 7 not in requested:
            message += '7日結果は要求していません'
        raise ValueError(message)


def validate_prediction_time(cutoff, moment, allow_boundary=False):
    """Default stays strict; an explicitly certified origin may equal cutoff."""
    import pandas as pd
    cutoff, moment = pd.Timestamp(cutoff), pd.Timestamp(moment)
    if pd.isna(cutoff) or pd.isna(moment) or moment < cutoff or (moment == cutoff and not allow_boundary):
        raise ValueError('Prediction snapshot overlaps model training; require a later origin '
                         'or the explicit verified exact-cutoff option')


def verify_cutoff_origin(model_root, source):
    """Boundary opt-in requires the completed exact snapshot training bundle."""
    from run_retraining import read_json
    from stage_cache import file_hash
    from snapshot_storage import storage_files
    model_root, source = Path(model_root).resolve(), Path(source).resolve()
    if completed_model_root(source) != model_root:
        raise ValueError('Boundary origin must be the exact completed training-target snapshot')
    state = read_json(model_root.parent/'training_state.json')
    observed = read_json(Path(state['observed_dir'])/'manifest.json')
    if observed.get('status') != 'completed' or state['context'].get('training_method') != 'group_crossfit_then_full_fit':
        raise ValueError('Boundary origin requires completed mature-only group-crossfit preparation')
    guards = observed.get('input_hashes', {})
    paths = storage_files(source)
    if not paths or any(guards.get(str(p.resolve())) != file_hash(p) for p in paths):
        raise ValueError('Boundary origin snapshot/evidence differs from its training version')
    return True
