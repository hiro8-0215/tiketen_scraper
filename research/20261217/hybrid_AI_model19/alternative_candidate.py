"""Source-only comparable inventory, and a guarded development alternative learner."""
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alternative_endpoints import MIN_FRACTION, MIN_YEN, normalized, qualified
from endpoint_labels import WINDOWS, current_price
from holdout_endpoint_audit import fresh_active

KEYS = ['event_id', 'ticket_id']
FEATURES = ('log_ask', 'quantity', 'log_age', 'log_days_to_show', 'log_inventory',
            'log_competing', 'log_cheaper', 'ask_to_median', 'ask_to_minimum')
REQUIRED_CONDITIONS = ('quantity','seat_tier','handover_channel','handover_timing','performance')
MIN_CLASSES = 40  # Development safeguard, not the independent adoption gate.
MIN_SHOWS = 3
SCHEMA = 'exact_show_logistic_v1'


def comparison_text_hash(value):
    text=' '.join(normalized(value).casefold().split())
    return sha256(text.encode()).hexdigest() if text else ''


def source_features(canonical, origin):
    active = fresh_active(canonical, origin)
    items = []
    for row in active.itertuples(index=False):
        fields = row._asdict()
        conditions = qualified(fields)
        quote = current_price(row)
        age = (origin - row.first_observed_at) / pd.Timedelta(days=1)
        to_show = (row.performance_at - origin) / pd.Timedelta(days=1)
        fresh = all(key in fields and (pd.isna(fields[key]) or fields[key] <= origin)
                    for key in ('state_checked_at', 'description_checked_at', 'content_checked_at'))
        performance = conditions[-1]
        group = (row.event_id, *performance) if performance is not None else None
        reason = ''
        if not fresh:
            reason = 'content_not_known_by_origin'
        elif not np.isfinite(age) or age < 0 or not np.isfinite(to_show) or to_show <= 0:
            reason = 'unknown_origin_or_performance_clock'
        elif None in conditions or not np.isfinite(quote):
            reason = 'source_price_or_conditions_unverified'
        items.append(dict(event_id=row.event_id, ticket_id=row.ticket_id,
                          physical=row.logical_id, text_hash=comparison_text_hash(fields.get('raw_description')),
                          group=group, market=(row.event_id, *conditions) if not reason else None,
                          ask=quote, quantity=conditions[0], log_age=np.log1p(max(age, 0.)),
                          log_days_to_show=np.log1p(max(to_show, 0.)), days_to_show=to_show,
                          log_ask=np.log(quote) if np.isfinite(quote) else np.nan,
                          abstain_reason=reason,
                          **{f'{k}_known':v is not None for k,v in zip(REQUIRED_CONDITIONS,conditions)},
                          public_ask_known=bool(np.isfinite(quote))))
    if not items:
        raise ValueError('No fresh source listing for alternative prediction')
    result = pd.DataFrame(items)
    valid = result.abstain_reason.eq('')
    for key in FEATURES:
        if key not in result:
            result[key] = np.nan
    show_counts = result.loc[valid].groupby('group', sort=False).size()
    for _, group in result.loc[valid].groupby('market', sort=False):
        px = np.sort(group.ask.to_numpy())
        cutoff = group.ask - np.maximum(MIN_YEN, group.ask * MIN_FRACTION)
        result.loc[group.index, 'log_inventory'] = np.log1p(show_counts[group.group.iloc[0]])
        result.loc[group.index, 'log_competing'] = np.log1p(len(px) - 1)
        result.loc[group.index, 'log_cheaper'] = np.log1p(np.searchsorted(px, cutoff, side='right'))
        result.loc[group.index, 'ask_to_median'] = np.log(group.ask / np.median(px))
        result.loc[group.index, 'ask_to_minimum'] = np.log(group.ask / px[0])
    return result


def attach_labels(features, labels):
    if labels.duplicated(KEYS + ['horizon_days']).any():
        raise ValueError('Duplicate outcome key')
    panel = features[KEYS].merge(pd.DataFrame({'horizon_days': WINDOWS}), how='cross')
    joined = panel.merge(labels[KEYS + ['horizon_days', 'outcome']], how='outer',
                         on=KEYS + ['horizon_days'], validate='one_to_one', indicator=True)
    if not joined._merge.eq('both').all() or not joined.outcome.isin([-1, 0, 1]).all():
        raise ValueError('Source and independently observed label cohorts differ')
    return joined.drop(columns='_merge').merge(features, on=KEYS, validate='many_to_one')


def support(frame):
    return {str(h): {str(c): {
                'rows': int(len(part)),
                'distinct_listings': int(part.physical.nunique()),
                'distinct_shows': int(part.group.nunique()),
            } for c in (-1, 0, 1) for part in [frame.loc[
                frame.horizon_days.eq(h) & frame.outcome.eq(c) & frame.abstain_reason.eq('')]]}
            for h in WINDOWS}


def eligible(frame, h):
    return (frame.horizon_days.eq(h) & frame.abstain_reason.eq('')
            & frame.days_to_show.gt(h))


def purge(frame, past):
    overlap = frame.physical.isin(past.physical) | (
        frame.text_hash.ne('') & frame.text_hash.isin(past.text_hash))
    return frame.loc[~overlap].copy(), int(overlap.sum())


def predict(bundle, features):
    if tuple(bundle['features']) != FEATURES or bundle['schema'] != SCHEMA:
        raise ValueError('Alternative source feature schema differs from the saved fit')
    probabilities = np.full((len(features), len(WINDOWS)), np.nan)
    natural = features.abstain_reason.eq('')
    for j, h in enumerate(WINDOWS):
        allowed = natural & features.days_to_show.gt(h)
        if allowed.any():
            model, calibrator = bundle['estimators'][h]
            base = model.predict_proba(features.loc[allowed, list(FEATURES)])[:, 1]
            probabilities[allowed.to_numpy(), j] = calibrator.predict_proba(
                logit(np.clip(base, 1e-6, 1-1e-6)).reshape(-1, 1))[:, 1]
    # Rows only serve a prefix of horizons. Enforce nested cumulative events on
    # that prefix, without replacing unserved horizons with estimated zeros.
    probabilities = np.maximum.accumulate(probabilities, axis=1)
    rows = features[KEYS + ['abstain_reason']].copy()
    return pd.concat([rows.assign(horizon_days=h, candidate=probabilities[:, j],
                                served=np.isfinite(probabilities[:, j]),
                                abstain_reason=rows.abstain_reason.mask(
                                    natural & ~features.days_to_show.gt(h), 'performance_not_after_horizon'))
                      for j, h in enumerate(WINDOWS)], ignore_index=True)


def fit(fit_rows, calibration_rows, check_rows, *, temporal_issues):
    cohorts = {'fit': fit_rows, 'calibration': calibration_rows, 'development_check': check_rows}
    fit_rows = fit_rows.copy()
    calibration_rows, removed_cal = purge(calibration_rows, fit_rows)
    check_rows, removed_check = purge(check_rows, pd.concat([fit_rows, cohorts['calibration']]))
    cohorts.update(calibration=calibration_rows, development_check=check_rows)
    natural = {name: frame.loc[frame.abstain_reason.eq('') & frame.days_to_show.gt(frame.horizon_days)]
               for name, frame in cohorts.items()}
    counts = {name: support(frame) for name, frame in natural.items()}
    shortages = [{'role': role, 'horizon_days': h, 'outcome': c, **count}
                 for role, horizons in counts.items() for h, classes in horizons.items()
                 for c, count in classes.items() if c in ('0', '1') and
                 (count['distinct_listings'] < MIN_CLASSES or count['distinct_shows'] < MIN_SHOWS)]
    report = {'support': counts, 'rows_purged_by_listing_or_text': {
        'calibration': removed_cal, 'development_check': removed_check}, 'shortages': shortages,
        'training_performed': False, 'unused_test_consumed': False, 'adoption_verified': False,
        'temporal_issues': temporal_issues,
        'status': 'not_fitted' if shortages or temporal_issues else 'development_fit'}
    if shortages or temporal_issues:
        return None, report

    bundle = {'schema': SCHEMA, 'features': FEATURES, 'estimators': {}, 'fit_prior': {}}
    for h in WINDOWS:
        samples = [f.loc[eligible(f, h) & f.outcome.ge(0)] for f in (fit_rows, calibration_rows)]
        train, cal = samples
        learner = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.))
        learner.fit(train[list(FEATURES)], train.outcome)
        base = learner.predict_proba(cal[list(FEATURES)])[:, 1]
        calibrated = LogisticRegression(max_iter=500, C=1.).fit(
            logit(np.clip(base, 1e-6, 1-1e-6)).reshape(-1, 1), cal.outcome)
        bundle['estimators'][h] = (learner, calibrated)
        bundle['fit_prior'][h] = float((train.outcome.sum()+1)/(len(train)+2))
    bundle['fit_prior'] = dict(zip(WINDOWS,np.maximum.accumulate(list(bundle['fit_prior'].values())).tolist()))
    def metrics(y, p):
        return dict(log_loss=float(log_loss(y, p, labels=[0, 1])),
                    brier=float(brier_score_loss(y, p)), auc=float(roc_auc_score(y, p)),
                    average_precision=float(average_precision_score(y, p)))
    preds = predict(bundle, check_rows.drop_duplicates(KEYS))
    scored = check_rows.merge(preds[KEYS + ['horizon_days', 'candidate', 'served']],
                              on=KEYS + ['horizon_days'], validate='one_to_one')
    result = {}
    for h in WINDOWS:
        all_rows = scored.loc[scored.horizon_days.eq(h)]
        rows = all_rows.loc[all_rows.outcome.ge(0) & all_rows.served]
        result[str(h)] = dict(rows=len(rows), all_rows=len(all_rows), unknown=int(all_rows.outcome.lt(0).sum()),
                              positive=int(rows.outcome.eq(1).sum()),
                              negative=int(rows.outcome.eq(0).sum()),
                              candidate=metrics(rows.outcome, rows.candidate),
                              training_prevalence=metrics(rows.outcome, np.full(len(rows), bundle['fit_prior'][h])))
    report.update(training_performed=True, development_check=result)
    return bundle, report
