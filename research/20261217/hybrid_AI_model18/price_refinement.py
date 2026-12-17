"""Isolated price diagnostics: fixed chronological folds, global objectives only."""
import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from dataset import boundaries, apply_boundaries
from experiments import forward_splits
from modeling import make_tabular, metrics, lgbm_base_parameters
from provenance import digest, fingerprint, read_json, save_joblib, write_json


RECIPES = {f'{objective}_{cohort}': (objective, cohort)
           for objective in ('log', 'yen', 'relative') for cohort in ('trimmed', 'all')}
BASE = 'log_trimmed'


def target_and_weights(y, objective):
    if objective == 'log':
        return np.log1p(y), None
    if objective == 'yen':
        return y / 10_000, None
    if objective == 'relative':
        # Bounded relative-error weighting; no routing by observed price at inference.
        weights = np.clip(np.median(y) / y, .5, 3.)
        return y / 10_000, weights / weights.mean()
    raise ValueError(f'Unknown objective: {objective}')


def training_cohorts(frame, valid):
    start = valid.prediction_at.min()
    known = frame.loc[frame.prediction_at.lt(start) & frame.label_observed_at.lt(start)
                      & ~frame.duplicate_group.isin(valid.duplicate_group)
                      & ~frame.logical_id.isin(valid.logical_id)]
    return {'all': known, 'trimmed': apply_boundaries(known, boundaries(known))}


def fit(frame, numeric, categorical, settings, objective):
    pre = make_tabular(numeric, categorical)
    x = pre.fit_transform(frame)
    y, weight = target_and_weights(frame.price.to_numpy(float), objective)
    model = LGBMRegressor(**lgbm_base_parameters('regression_l1', settings['params'], settings['iterations']))
    model.fit(x, y, sample_weight=weight)
    return {'model': model, 'preprocessor': pre, 'objective': objective}


def predict(payload, frame):
    raw = payload['model'].booster_.predict(payload['preprocessor'].transform(frame))
    return np.maximum(0, np.expm1(raw) if payload['objective'] == 'log' else 10_000 * raw)


def score(frame, name):
    low = frame.loc[frame.price.le(5000)]
    return {**metrics(frame.price, frame[name]),
            'under_5001_yen': metrics(low.price, low[name]) if len(low) else None}


def pick(development):
    # Select only from the first two windows, with MAE guardrail vs the incumbent.
    scores = {name: score(development, name) for name in RECIPES}
    eligible = [k for k, s in scores.items() if s['mae_yen'] <= scores[BASE]['mae_yen'] * 1.02]
    return min(eligible, key=lambda k: (scores[k]['mape_pct'], scores[k]['mae_yen'], k)), scores


def run(source, output_root):
    sources = ('features.joblib', 'spec.json', 'selection.json',
               'recent_inherited/development_predictions.csv', 'report.json')
    hashes = {name: digest(source / name) for name in sources}
    spec = read_json(source / 'spec.json')
    recipe = read_json(source / 'selection.json')['candidates']['recent_inherited_lgbm_log_mae']
    contract = {'source': str(source), 'hashes': hashes, 'code': digest(__file__),
                'dependencies': {name: digest(Path(__file__).with_name(name))
                                 for name in ('dataset.py', 'experiments.py', 'modeling.py', 'config.py')},
                'recipes': RECIPES}
    output = output_root / fingerprint(contract)[:20]
    if (output / 'report.json').is_file():
        return output
    output.mkdir(parents=True, exist_ok=True)
    train, future = joblib.load(source / 'features.joblib')
    if not (train.label_observed_at.le(pd.Timestamp(spec['cutoff'])).all() and train.logical_id.is_unique):
        raise ValueError('Training source violates cutoff/identity contract')
    params = recipe['settings']['lgbm_log_mae']
    numeric, categorical = recipe['numeric'], recipe['categorical']
    parts = []
    for fold, trimmed_ids, valid_ids in forward_splits(train):
        valid = train.loc[valid_ids]
        cohorts = training_cohorts(train, valid)
        if not cohorts['trimmed'].index.equals(pd.Index(trimmed_ids)):
            raise ValueError('Incumbent training cohort differs from the archived split')
        part = valid[['logical_id', 'event_id', 'prediction_at', 'price']].copy().assign(fold=fold)
        for name, (objective, cohort) in RECIPES.items():
            print(f'fold={fold} recipe={name} train={len(cohorts[cohort])} valid={len(valid)}', flush=True)
            part[name] = predict(fit(cohorts[cohort], numeric, categorical, params, objective), valid)
        parts.append(part)
    predictions = pd.concat(parts, ignore_index=True)
    old = pd.read_csv(source / 'recent_inherited/development_predictions.csv', dtype={'logical_id': str})
    aligned = predictions.merge(old[['logical_id', 'fold', 'price', 'lgbm_log_mae']],
                                on=['logical_id', 'fold', 'price'], validate='one_to_one')
    if len(aligned) != len(predictions) or len(aligned) != len(old):
        raise ValueError('Incumbent and experiment do not share the same evaluation rows')
    max_baseline_delta = float((aligned[BASE] - aligned.lgbm_log_mae).abs().max())
    if max_baseline_delta > .01:
        raise ValueError(f'Incumbent replay prediction mismatch: {max_baseline_delta:.6f} yen')
    last = predictions.fold.max()
    winner, selection = pick(predictions.loc[predictions.fold.lt(last)])
    objective, cohort = RECIPES[winner]
    final_train = train if cohort == 'all' else apply_boundaries(train, boundaries(train))
    candidate = fit(final_train, numeric, categorical, params, objective)
    candidate.update(numeric=numeric, categorical=categorical, cutoff=spec['cutoff'],
                     recipe=winner, train_ids=final_train.logical_id.tolist())
    future = future.loc[future.seen_listing & ~future.duplicate_group.isin(train.duplicate_group)
                        & ~future.logical_id.isin(train.logical_id)].copy()
    later = future[['logical_id', 'event_id', 'prediction_at', 'price']].copy()
    if len(later):
        later['candidate'] = predict(candidate, future)
    if any(digest(source / name) != value for name, value in hashes.items()):
        raise ValueError('Source changed during evaluation')
    predictions.to_csv(output / 'development_predictions.csv', index=False)
    later.to_csv(output / 'later_predictions.csv', index=False)
    save_joblib(output / 'price_candidate.joblib', candidate)
    report = {'status': 'diagnostic_not_promoted', 'contract': contract, 'winner': winner,
              'row_counts': {'selection': int(predictions.fold.lt(last).sum()),
                             'later_development': int(predictions.fold.eq(last).sum()),
                             'future_diagnostic': len(future), 'trained': len(final_train)},
              'incumbent_replay_max_difference_yen': max_baseline_delta,
              'selection': selection,
              'later_development': {k: score(predictions.loc[predictions.fold.eq(last)], k) for k in RECIPES},
              'future_diagnostic': score(later, 'candidate') if len(later) else None,
              'limitation': 'Known historical periods and a tiny source holdout; no independent adoption test.'}
    write_json(output / 'report.json', report)
    return output


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output-root', type=Path, default=here/'artifacts_v2'/'price_refinement')
    args = parser.parse_args()
    print(run(args.source.resolve(), args.output_root.resolve()), flush=True)


if __name__ == '__main__':
    main()
