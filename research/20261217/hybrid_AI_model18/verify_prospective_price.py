"""Validate source-only price forecasts and their matching eventual sales."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from prospective_price import MODELS, digest, read_json, write_json
from demand_rank_candidate import logical_key
from fit_first_common import HORIZONS
from frozen_candidate_round import check_hashes, open_contract
from holdout_semantic_scope import read_scope
from snapshot_inputs import pair_identities
from verify_prospective_forecasts import run as audit_upstream

KEYS = ['logical_id', 'ticket_id', 'event_id']
PRICES = ['model16', 'model18', 'model18_refined', 'past_event_median', 'asking_price_at_origin']
METADATA = ['asof_ask', 'quantity']
COLUMNS = KEYS + METADATA + PRICES


def validate_forecast(frame):
    if (set(frame.columns) != set(COLUMNS) or frame.empty or frame[KEYS].isna().any().any()
            or frame.logical_id.duplicated().any() or not np.isfinite(frame[PRICES]).all().all()
            or frame.asof_ask.le(0).any() or not frame.asof_ask.eq(frame.asking_price_at_origin).all()):
        raise ValueError('Unexpected or outcome-dependent price forecasts')


def match_prices(sealed, scored, aliases):
    validate_forecast(sealed)
    # Predict a wider universe first, then match only genuine observed sales.
    # Keep the same physical source row even if a later alias remaps its ID.
    a = sealed.assign(logical_id=[logical_key(e, k, aliases) for e, k in
                                   zip(sealed.event_id, sealed.logical_id)])
    a = a.loc[a.logical_id.isin(scored.logical_id)]
    b = scored[COLUMNS]
    if (b.empty or b.logical_id.duplicated().any() or a.logical_id.duplicated().any()
            or set(a.logical_id) != set(b.logical_id)):
        raise ValueError('Scored sale does not uniquely match an existing price forecast')
    a, b = (f.sort_values('logical_id').reset_index(drop=True) for f in (a, b))
    pd.testing.assert_frame_equal(a[KEYS + METADATA], b[KEYS + METADATA],
                                  check_exact=True, check_dtype=False)
    diff = (a[PRICES] - b[PRICES]).abs()
    if not (diff <= 1e-6).all().all():
        raise ValueError('Mature scoring changed one or more presaved price estimates')
    return {'matched_sales': len(a), 'max_abs_difference_yen': float(diff.to_numpy().max())}


def run(scope, contract_path, mature_scope=None):
    fixed = open_contract(contract_path)
    upstream = audit_upstream(scope, contract_path, mature_scope)
    if upstream['pending']:
        raise ValueError('Need a verified registered origin')
    folder = scope/'price_origin'
    receipt_path, pred_path = folder/'report.json', folder/'predictions.joblib'
    receipt = read_json(receipt_path)
    registration = read_json(contract_path.with_name('origin.json'))
    sem = read_json(folder/'price_semantic_report.json')
    expected = {str(path): fixed['components']['price'][k] for k, path in MODELS.items()}
    horizon = (pd.Timestamp(upstream['origin_jst']) +
               pd.Timedelta(days=min(HORIZONS))).tz_localize('Asia/Tokyo')
    if (receipt['status'] != 'forecast_before_outcomes_matured'
            or not pd.Timestamp(registration['registered_at_utc']) <= pd.Timestamp(receipt['sealed_at_utc']) < horizon
            or receipt['origin_jst'] != upstream['origin_jst']
            or receipt['contract_sha256'] != digest(contract_path)
            or receipt['scope_sha256'] != digest(scope/'scope.json')
            or receipt['observed_outcome_files_read'] != 0 or receipt['models'] != expected
            or receipt['semantic_sha256'] != sem['sha256']
            or sem['status'] != 'completed' or Path(sem['cache']) != folder/'price_semantic_features.json'
            or sem['sha256'] != digest(sem['cache'])
            or receipt['predictions_sha256'] != digest(pred_path)):
        raise ValueError('Price predictions are not the sealed version')
    forecast = joblib.load(pred_path)
    validate_forecast(forecast)
    if len(forecast) != receipt['rows']:
        raise ValueError('Price forecast count changed')
    status = {'status': 'verified_sealed_prices', 'origin_jst': upstream['origin_jst'],
              'forecasts': len(forecast), 'receipt_sha256': digest(receipt_path)}
    if mature_scope is None:
        return status
    _, plan = read_scope(mature_scope)
    report_path, = (mature_scope/'price_holdout').glob('*/report.json')
    evaluation = read_json(report_path)
    scored = report_path.with_name('predictions.joblib')
    if (upstream.get('status') != 'prospective_predictions_reproduced'
            or plan['contract']['price_label_days'] != max(HORIZONS)
            or evaluation['status'] != 'diagnostic_not_promoted'
            or evaluation['contract']['scope'] != digest(mature_scope/'scope.json')
            or evaluation['contract']['models'] != fixed['components']['price']
            or evaluation['prediction_sha256'] != digest(scored)):
        raise ValueError('Need a verified mature price evaluation with the same frozen weights')
    normalized = read_json(mature_scope/'normalized_snapshots.json')
    check_hashes(normalized['files'])
    aliases = pair_identities([Path(normalized[k]) for k in ('source','target')])
    matched = match_prices(forecast, joblib.load(scored), aliases)
    if matched['matched_sales'] != evaluation['rows']:
        raise ValueError('Mature price evaluation count differs')
    status.update(matched, status='prospective_price_estimates_reproduced',
                  scored_report_sha256=digest(report_path))
    output = mature_scope/'prospective_price_reproduction.json'
    if output.exists() and read_json(output) != status:
        raise ValueError('Do not replace a prior mature price verification')
    if not output.exists():
        write_json(output, status)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--mature-scope', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.scope.resolve(), args.contract.resolve(),
                         args.mature_scope.resolve() if args.mature_scope else None), indent=2))
