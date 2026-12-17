"""Explicit forward development folds, controlled experts, global blending."""
import copy
import time

import numpy as np
import pandas as pd

from config import FORBIDDEN_MODEL_COLUMNS, PIPELINE_VERSION
from data_loader import catboost_frame
from dataset import apply_boundaries, boundaries
from modeling import make_tabular, fit_lgbm_full, fit_catboost_full, metrics

EXPERTS = ('lgbm_log_mae', 'catboost_raw_mae')
RECENT = ('recent_sold_count', 'recent_sold_shrunk_mean')


def forward_splits(frame, n_splits=3, min_train=100, min_valid=20):
    """Whole prediction-time blocks; purge unavailable labels and text groups.

    These are development folds, not unbiased Model16 performance estimates:
    inherited Model16 hyperparameters may have seen their labels previously.
    """
    # Partition the population actually evaluated. Sold-first rows may train
    # the experts but must not create empty validation blocks after filtering.
    eligible = frame.loc[frame.seen_listing.astype(bool)] if 'seen_listing' in frame else frame
    times = np.sort(eligible.prediction_at.unique())
    if len(times) < n_splits + 1:
        raise ValueError('Too few distinct prediction times for development folds')
    chunks = np.array_split(times, n_splits + 1)
    result = []
    for fold, chunk in enumerate(chunks[1:]):
        start = pd.Timestamp(chunk[0])
        valid = eligible[eligible.prediction_at.isin(chunk)]
        train = frame[frame.prediction_at.lt(start) & frame.label_observed_at.lt(start)]
        train = train[~train.duplicate_group.isin(valid.duplicate_group)]
        train = apply_boundaries(train, boundaries(train))
        if len(train) < min_train or len(valid) < min_valid:
            raise ValueError(f'Fold {fold}: train={len(train)}, valid={len(valid)}; insufficient chronological data')
        assert train.label_observed_at.max() < valid.prediction_at.min()
        assert not set(train.logical_id) & set(valid.logical_id)
        assert not set(train.duplicate_group) & set(valid.duplicate_group)
        result.append((fold, train.index.to_numpy(), valid.index.to_numpy()))
    return result


def settings_from_reference(ref, refine=False):
    settings = {}
    for name in EXPERTS:
        source = ref['report']['final_tuned'][name]
        settings[name] = {'params': copy.deepcopy(source['params']),
                          'iterations': max(50, int(np.median(source['iterations'])))}
    alternatives = {'inherited': settings}
    if refine:
        # One explicitly bounded candidate, same training rows and iterations.
        regularized = copy.deepcopy(settings)
        regularized['lgbm_log_mae']['params']['min_child_samples'] = max(20, settings['lgbm_log_mae']['params'].get('min_child_samples', 20) * 2)
        regularized['lgbm_log_mae']['params']['reg_lambda'] = max(1.0, settings['lgbm_log_mae']['params'].get('reg_lambda', 0) * 2)
        regularized['catboost_raw_mae']['params']['l2_leaf_reg'] = max(6.0, settings['catboost_raw_mae']['params'].get('l2_leaf_reg', 3) * 2)
        alternatives['regularized'] = regularized
    return alternatives


def feature_schema(ref, frame, profile):
    numeric = list(ref['payload']['numeric'])
    categorical = list(ref['payload']['categorical'])
    if profile == 'recent':
        numeric = list(dict.fromkeys(numeric + list(RECENT)))
    elif profile == 'no_semantic':
        numeric = [c for c in numeric if not c.startswith('semantic_')]
        categorical = [c for c in categorical if not c.startswith('semantic_')]
    elif profile != 'compatible':
        raise ValueError(profile)
    forbidden = FORBIDDEN_MODEL_COLUMNS | {'prediction_at', 'feature_observed_at', 'label_observed_at', 'seen_listing', '_sold_price'}
    if set(numeric + categorical) & forbidden:
        raise ValueError('Forbidden feature in reference schema')
    missing = set(numeric + categorical) - set(frame)
    if missing:
        raise ValueError(f'Missing reference features: {sorted(missing)}')
    # Do not choose dimensions based on future feature values.
    return numeric, categorical


def single_expert_selection(oof, index):
    """Reuse the same development predictions; no additional training."""
    weights = np.eye(len(EXPERTS))[index]
    check = oof[oof.fold.eq(oof.fold.max())]
    return {'weight_mode': 'single', 'weights': weights.tolist(),
            'check': metrics(check.price, check[list(EXPERTS)].to_numpy() @ weights)}


def fit_expert(name, frame, numeric, categorical, settings):
    started = time.perf_counter()
    print(f'[Model18] {name}: rows={len(frame):,}, dimensions={len(numeric)+len(categorical)}, rounds={settings["iterations"]}', flush=True)
    if name == 'lgbm_log_mae':
        pre = make_tabular(numeric, categorical)
        x = pre.fit_transform(frame)
        model = fit_lgbm_full(x, frame.price.to_numpy(), name, settings['params'], settings['iterations'])
        result = {'model': model, 'preprocessor': pre}
        result['encoded_dimensions'] = int(x.shape[1])
    else:
        model = fit_catboost_full(catboost_frame(frame, numeric, categorical), frame.price.to_numpy(), categorical, settings['params'], settings['iterations'])
        result = {'model': model, 'encoded_dimensions': len(numeric)+len(categorical)}
    result['fit_seconds'] = time.perf_counter() - started
    return result


def predict_expert(name, expert, frame, numeric, categorical):
    if name.startswith('lgbm'):
        raw = expert['model'].booster_.predict(expert['preprocessor'].transform(frame))
        result = np.expm1(raw) if name == 'lgbm_log_mae' else raw * 10000
    elif name == 'catboost_raw_mae':
        result = expert['model'].predict(catboost_frame(frame, numeric, categorical)) * 10000
    else:
        raise ValueError(f'Unsupported expert {name}')
    if not np.isfinite(result).all():
        raise ValueError('Non-finite expert prediction')
    return np.maximum(0, result)


def predict(payload, frame):
    values, weights = [], []
    for name, weight in zip(payload['expert_order'], payload['weights']):
        if weight <= 1e-8:
            continue
        values.append(predict_expert(name, payload['experts'][name], frame, payload['numeric'], payload['categorical']))
        weights.append(weight)
    if not weights or not np.isclose(sum(weights), 1):
        raise ValueError('Invalid reference or candidate ensemble weights')
    return np.column_stack(values) @ weights


def inherited_weights(ref):
    values = np.array([ref['report']['production_weights'].get(n, 0) for n in EXPERTS], float)
    if values.sum() <= 0:
        raise ValueError('No weight for Model18 experts')
    return values / values.sum()


def choose_weights(y, matrix, inherited, tolerance=0.10):
    """MAE selection subject to MAPE vs inherited blend, one weight for all rows."""
    baseline = metrics(y, matrix @ inherited)
    best, score = np.array(inherited), baseline['mae_yen']
    for weight in np.linspace(0, 1, 101):
        candidate = np.array([weight, 1-weight])
        report = metrics(y, matrix @ candidate)
        if report['mape_pct'] <= baseline['mape_pct'] + tolerance and report['mae_yen'] < score:
            best, score = candidate, report['mae_yen']
    return best


def development_selection(oof, inherited):
    """Choose weights on earlier folds; compare recipes on the last fold."""
    last = oof.fold.max()
    fit = oof[oof.fold.lt(last)]
    check = oof[oof.fold.eq(last)]
    if fit.empty or check.empty:
        raise ValueError('Separate weight-selection and recipe-check folds are required')
    tuned = choose_weights(fit.price.to_numpy(), fit[list(EXPERTS)].to_numpy(), inherited)
    p = check[list(EXPERTS)].to_numpy()
    base = metrics(check.price, p @ inherited)
    tuned_score = metrics(check.price, p @ tuned)
    improve = tuned_score['mae_yen'] < base['mae_yen'] and tuned_score['mape_pct'] <= base['mape_pct'] + .10
    weights = tuned if improve else inherited
    residual = oof[list(EXPERTS)].to_numpy() - oof.price.to_numpy()[:, None]
    return {'weight_mode': 'adjusted' if improve else 'inherited', 'weights': weights.tolist(),
            'check': tuned_score if improve else base, 'check_inherited': base,
            'check_adjusted': tuned_score, 'weight_fit_rows': len(fit), 'check_rows': len(check),
            'expert_metrics': {n: metrics(oof.price, oof[n]) for n in EXPERTS},
            'residual_correlation': pd.DataFrame(residual).corr().iloc[0, 1]}


def make_payload(experts, numeric, categorical, weights, cutoff, train_ids):
    return dict(pipeline_version=PIPELINE_VERSION, experts=experts, expert_order=list(EXPERTS),
                numeric=numeric, categorical=categorical, weights=list(weights),
                cutoff=str(cutoff), train_ids=list(train_ids))
