"""Group crossfit for fitting, not a replacement for future-period evaluation."""
import hashlib
import numpy as np
import pandas as pd

HORIZONS = (1, 3, 5, 7)
FOLDS = 4
METHOD = 'group_crossfit_then_full_fit'


def group_fold(value):
    return int(hashlib.sha256(('42|' + str(value)).encode()).hexdigest()[:16], 16) % FOLDS


def group_splits(frame, target, required):
    """Same physical/text group always stays in one fold, across horizons/models."""
    if frame.empty or frame.duplicate_group.isna().any():
        raise ValueError(f'{target}: empty cohort or missing group identity')
    if set(frame[target].astype(int).unique()) != set(required):
        raise ValueError(f'{target}: mature target classes are missing: {frame[target].value_counts().to_dict()}')
    folds = frame.duplicate_group.map(group_fold).to_numpy()
    splits = []
    for fold in range(FOLDS):
        train, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if not len(valid) or set(frame.iloc[train][target].astype(int).unique()) != set(required):
            raise ValueError(f'{target}: group fold {fold} lacks independent training classes/validation rows')
        splits.append((fold, train, valid))
    return splits


def cohort_audit(frame, kind):
    prefix, required = ('state', (0, 1, 2)) if kind == 'demand' else ('alternative', (0, 1))
    report = {'ok': True, 'training_executed': False, 'method': METHOD,
              'future_evaluation_status': 'pending', 'horizons': {}}
    for h in HORIZONS:
        target = f'{prefix}_{h}d'
        item = {'ok': False}
        report['horizons'][str(h)] = item
        try:
            if target not in frame:
                raise ValueError(f'Missing {target}')
            part = frame[frame[target].ge(0)].reset_index(drop=True)
            # Counts and matching inputs exist even if a classifier cannot
            # be fitted. Do not report a failed class audit as zero buy inputs.
            item.update(rows=len(part), groups=int(part.duplicate_group.nunique()),
                        source_times=int(part.landmark_at.nunique()),
                        classes={str(k): int(v) for k, v in part[target].value_counts().items()},
                        planned_keys=sorted((str(r.ticket_id), str(pd.Timestamp(r.landmark_at)))
                                            for r in part.itertuples()))
            splits = group_splits(part, target, required)
            item.update(ok=True, folds=[{'fold': fold, 'training': len(a), 'validation': len(b)}
                                        for fold, a, b in splits])
        except (ValueError, KeyError) as error:
            item['error'] = str(error)
            report['ok'] = False
    return report


def aligned_audit(reports):
    result = {'ok': True, 'rows': {}}
    for h in map(str, HORIZONS):
        shared = (set(map(tuple, reports['demand']['horizons'][h].get('planned_keys', [])))
                  & set(map(tuple, reports['alternative']['horizons'][h].get('planned_keys', []))))
        result['rows'][h] = len(shared)
        result['ok'] &= bool(shared)
    return result
