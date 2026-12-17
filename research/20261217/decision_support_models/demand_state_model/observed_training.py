"""Verified observed-cohort input; no final-snapshot daily backfill."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd
from config import HORIZONS_DAYS, N_TEMPORAL_FOLDS, LGBM_PARAMS, MODEL_DIR
from modeling import temporal_group_splits


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require_observed_training(tickets):
    if ('observation_state' in tickets
            and tickets.observation_state.fillna('').ne('').any()):
        raise RuntimeError(
            'Modern snapshots cannot be backfilled into historical daily rows. '
            'Run [25][5 再学習準備]; use a verified observed-frame after its '
            'temporal/class gates pass. Original data and models are preserved.')


def audit_frame(frame, kind):
    prefix = 'state' if kind == 'demand' else 'alternative'
    required = {0, 1, 2} if kind == 'demand' else {0, 1}
    result = {'ok': True, 'training_executed': False, 'kind': kind,
              'rows': len(frame), 'horizons': {}}
    for horizon in HORIZONS_DAYS:
        target = f'{prefix}_{horizon}d'
        if target not in frame:
            result['ok'] = False
            result['horizons'][str(horizon)] = {'ok': False, 'reason': 'Missing target column'}
            continue
        eligible = frame[frame[target].ge(0)].reset_index(drop=True)
        counts = eligible.drop_duplicates(['ticket_id', target])[target].value_counts()
        dates = eligible.landmark_at.dt.floor('D').nunique()
        item = {'ok': False, 'rows': len(eligible),
                'independent_prediction_days': int(dates),
                'unique_tickets_per_class': {str(k): int(v) for k,v in counts.items()}}
        result['horizons'][str(horizon)] = item
        if set(counts.index) != required:
            item['reason'] = 'Not all target classes have matured evidence'
        elif dates < N_TEMPORAL_FOLDS + 1:
            item['reason'] = f'Need at least {N_TEMPORAL_FOLDS+1} independent prediction days before purged CV'
        else:
            try:
                splits = list(temporal_group_splits(
                    eligible[['duplicate_group','landmark_at',target]], horizon,
                    target=target, min_class_count=int(LGBM_PARAMS['min_child_samples'])))
                if len(splits) != N_TEMPORAL_FOLDS:
                    raise ValueError('Wrong fold count')
                folds = []
                for fold, ti, vi in splits:
                    a, b = eligible.loc[ti], eligible.loc[vi]
                    unique = a.drop_duplicates(['ticket_id', target])[target].value_counts()
                    if (set(unique.index) != required
                            or unique.min() < int(LGBM_PARAMS['min_child_samples'])
                            or b.empty
                            or (a.landmark_at+pd.Timedelta(days=horizon)).max() >= b.landmark_at.min()
                            or set(a.duplicate_group) & set(b.duplicate_group)):
                        raise ValueError('Insufficient independent classes or unsafe time/group split')
                    folds.append({'fold':int(fold), 'train_rows':len(a), 'valid_rows':len(b)})
                item.update(ok=True, folds=folds)
            except (ValueError, RuntimeError) as error:
                item['reason'] = str(error)
        result['ok'] &= item['ok']
    return result


def load_observed_frame(path, require_ready=True):
    path = Path(path).resolve()
    meta_path = path.with_suffix('.manifest.json')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    expected_kind='demand' if MODEL_DIR.name=='demand_state_model' else 'alternative'
    if meta.get('kind')!=expected_kind:
        raise ValueError('Wrong model kind in observed frame')
    if meta.get('schema') != 'observed_cohort_v1' or file_hash(path) != meta['frame_sha256']:
        raise ValueError('Observed frame manifest/hash mismatch')
    for name, expected in meta['input_hashes'].items():
        if file_hash(name) != expected:
            raise ValueError('Observed-frame input changed: '+name)
    frame = joblib.load(path)  # Local verified project artifact only.
    if (not isinstance(frame,pd.DataFrame) or frame.attrs.get('schema') != 'observed_cohort_v1'
            or not frame.attrs.get('no_daily_backfill')
            or not frame.attrs.get('labels_fully_matured_only')):
        raise ValueError('Not a verified observed-cohort frame')
    if not {'ticket_id','duplicate_group','landmark_at'}.issubset(frame):
        raise ValueError('Observed frame identifiers missing')
    if frame.duplicated(['ticket_id','landmark_at']).any():
        raise ValueError('Duplicate physical ticket / prediction time')
    cutoff = pd.Timestamp(frame.attrs['observation_cutoff'])
    for horizon in HORIZONS_DAYS:
        target = ('state' if meta['kind']=='demand' else 'alternative')+f'_{horizon}d'
        if target in frame and (frame.loc[frame[target].ge(0),'landmark_at']
                +pd.Timedelta(days=horizon)).gt(cutoff).any():
            raise ValueError('Immature labels in observed training frame')
    report = audit_frame(frame, meta['kind'])
    if require_ready and not report['ok']:
        raise RuntimeError('Observed training is not ready: '+json.dumps(report,ensure_ascii=False))
    fingerprint = hashlib.sha256(meta_path.read_bytes()+path.read_bytes()).hexdigest()
    return frame, cutoff, fingerprint, report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('frame',type=Path)
    args=parser.parse_args()
    _,_,_,report=load_observed_frame(args.frame, require_ready=False)
    print('OBSERVED_READINESS_JSON='+json.dumps(report,ensure_ascii=False))

