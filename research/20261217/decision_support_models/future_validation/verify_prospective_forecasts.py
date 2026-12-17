"""Audit sealed source-only forecasts and match them to a later scored holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from demand_rank_candidate import logical_key
from fit_first_common import HORIZONS
from frozen_candidate_round import open_contract, read
from holdout_semantic_scope import read_scope
from progress import atomic_json
from snapshot_inputs import pair_identities
from stage_cache import file_hash
from verify_holdout_outputs import load_verified

KEYS = ['ticket_id', 'event_id', 'landmark_at', 'horizon_days', 'recipe']
REQUIRED = {'demand': ['p_active','p_sold','p_deleted'], 'alternative': ['p_alternative']}
METADATA = {'demand': ['price','fair_price','market_price_q25'], 'alternative': ['price']}


def match_rows(origin, scored, kind, aliases):
    original = origin.copy()
    original['ticket_id'] = [logical_key(e, t, aliases) for e,t in zip(original.event_id, original.ticket_id)]
    if original.duplicated(KEYS).any() or scored.duplicated(KEYS).any():
        raise ValueError('Ambiguous forecast keys after confirmed alias reconciliation')
    a, b = [x.sort_values(KEYS).reset_index(drop=True) for x in (original, scored)]
    pd.testing.assert_frame_equal(a[KEYS], b[KEYS], check_exact=True)
    p = REQUIRED[kind]
    if not np.allclose(a[p], b[p], atol=1e-8, rtol=0):
        raise ValueError(f'{kind} mature evaluation does not reproduce its sealed probabilities')
    for col in METADATA[kind]:
        if not np.allclose(a[col], b[col], atol=1e-7, rtol=0, equal_nan=True):
            raise ValueError(f'Source-time {col} changed for {kind}')
    return {'rows': len(a), 'unique_ticket_ids': int(a.ticket_id.nunique()),
            'max_abs_probability_difference': float(np.abs(a[p].to_numpy()-b[p].to_numpy()).max())}


def check_origin(forecast, origin, kind, committed):
    names = set(KEYS + REQUIRED[kind] + METADATA[kind])
    if (set(forecast.columns) != names or forecast.duplicated(KEYS).any()
            or not forecast.landmark_at.eq(origin).all()
            or set(forecast.horizon_days) != set(HORIZONS)
            or set(forecast.recipe) != {committed['baseline'], committed['candidate']}):
        raise ValueError('A sealed forecast contains outcome columns or unexpected prediction keys')
    cube = forecast.sort_values(KEYS).groupby(['ticket_id','event_id','recipe'], sort=False)
    p = forecast[REQUIRED[kind]].to_numpy(float)
    causes = ['p_sold','p_deleted'] if kind == 'demand' else ['p_alternative']
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1+1e-10).any()
            or not cube.size().eq(len(HORIZONS)).all()
            or (cube[causes].diff().dropna().to_numpy() < -1e-8).any()
            or (kind == 'demand' and not np.allclose(p.sum(axis=1), 1, atol=1e-8, rtol=0))):
        raise ValueError('Invalid or decreasing cumulative probabilities in a sealed forecast')


def read_origin(scope, contract_path):
    contract = open_contract(contract_path)
    registration = contract_path.with_name('origin.json')
    proof = read(registration)
    _, plan = read_scope(scope)
    if (plan['status'] != 'source_only' or plan['contract']['registration'] != file_hash(registration)
            or plan['contract']['contract'] != file_hash(contract_path)
            or plan['contract']['source'] != proof['snapshot_evidence_sha256']
            or plan['source'] != proof['snapshot']
            or plan['start_jst'] != proof['observed_origin_jst']):
        raise ValueError('Prospective inputs do not match the pre-registered observation')
    origin = pd.Timestamp(plan['start_jst'])
    maturity = (origin + pd.Timedelta(days=min(HORIZONS))).tz_localize('Asia/Tokyo')
    frames, checks, pending = {}, {}, []
    for kind in REQUIRED:
        report_path = scope / f'{kind}_origin_report.json'
        forecast_path = scope / f'{kind}_origin_predictions.joblib'
        if not report_path.exists():
            pending.append(kind)
            continue
        report = read(report_path)
        prediction_hash = file_hash(forecast_path)
        if (report['status'] != 'forecast_before_outcomes_matured'
                or not pd.Timestamp(proof['registered_at_utc']) <= pd.Timestamp(report['sealed_at_utc']) < maturity
                or report['scope_sha256'] != file_hash(scope/'scope.json')
                or report['observed_outcome_files_read'] != 0 or report['origin_jst'] != str(origin)
                or report['model_sha256'] != contract['components'][kind]['sha256']
                or report['semantic_sha256'] != file_hash(scope/'decision_semantic_features.csv')
                or report['predictions_sha256'] != prediction_hash):
            raise ValueError(f'{kind} forecast is not the prospective sealed version')
        frame = joblib.load(forecast_path)
        check_origin(frame, origin, kind, contract['components'][kind])
        if len(frame) != report['rows']:
            raise ValueError('Sealed row count differs')
        frames[kind] = frame
        checks[kind] = {'rows': len(frame), 'sealed_at_utc': report['sealed_at_utc'], 'sha256': prediction_hash}
    return frames, {'origin_jst': plan['start_jst'], 'checks': checks, 'pending': pending}, proof


def run(scope, contract, mature_scope=None):
    frames, result, origin = read_origin(scope, contract)
    if mature_scope is None:
        return result
    if result['pending']:
        raise ValueError('Both source-only forecasts must be sealed to match scored results')
    _, plan = read_scope(mature_scope)
    if plan['source'] != origin['snapshot'] or plan['start_jst'] != result['origin_jst']:
        raise ValueError('The scored holdout uses a different origin')
    receipt = mature_scope / 'holdout_verification.json'
    verified = read(receipt)
    if verified['status'] != 'verified_diagnostic':
        raise ValueError('The scored holdout has no verified demand/alternative receipt')
    if pd.Timestamp(verified['target_jst']) < pd.Timestamp(origin['earliest_result_jst']):
        raise ValueError('The scored holdout has not matured for seven days')
    normalized = read(mature_scope / 'normalized_snapshots.json')
    if any(file_hash(p) != v for p,v in normalized['files'].items()):
        raise ValueError('The comparative snapshot normalization changed')
    aliases = pair_identities([Path(normalized['source']),Path(normalized['target'])])
    result['paired'] = {}
    for kind, frame in frames.items():
        report, scored, hashes = load_verified(mature_scope, kind)
        if any(verified['input_hashes'].get(name) != v for name,v in hashes.items()):
            raise ValueError('Scored predictions differ from their verification receipt')
        result['paired'][kind] = match_rows(frame, scored, kind, aliases)
        result['paired'][kind]['evaluation_receipt_sha256'] = file_hash(receipt)
    result['status'] = 'prospective_predictions_reproduced'
    report_path = mature_scope / 'prospective_reproduction.json'
    if report_path.is_file() and read(report_path) != result:
        raise ValueError('Do not replace an existing prospective reconciliation')
    if not report_path.is_file():
        atomic_json(report_path, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--mature-scope', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.scope.resolve(), args.contract.resolve(),
                         args.mature_scope.resolve() if args.mature_scope else None), indent=2))
