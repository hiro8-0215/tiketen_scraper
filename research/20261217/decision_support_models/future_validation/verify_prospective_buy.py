"""Match sealed buy actions to the same actions in a mature, verified replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from demand_rank_candidate import logical_key
from fit_first_common import HORIZONS
from frozen_candidate_round import BUY_MODELS, check_hashes, open_contract, read
from progress import atomic_json
from prospective_buy_forecasts import ACTION_KEYS, OUTPUT, RECEIPT, validate_actions
from snapshot_inputs import pair_identities
from stage_cache import file_hash, fingerprint
from verify_prospective_forecasts import run as audit_upstream


def match_actions(sealed, scored, aliases):
    original = sealed.copy()
    original['ticket_id'] = [logical_key(e, t, aliases)
                             for e, t in zip(original.event_id, original.ticket_id)]
    validate_actions(original)
    validate_actions(scored)
    lhs, rhs = (f[ACTION_KEYS + ['action']].sort_values(ACTION_KEYS).reset_index(drop=True)
                for f in (original, scored))
    pd.testing.assert_frame_equal(lhs, rhs, check_exact=True)
    return {'rows': len(lhs), 'pair_keys': len(lhs[ACTION_KEYS[:-2]].drop_duplicates())}


def score_actions(policies, direct):
    parts = [policies.rename(columns={'recipe': 'policy'}),
             direct.loc[direct.method.eq('selected')].assign(policy='direct_buy')]
    return pd.concat([f[ACTION_KEYS + ['action']] for f in parts], ignore_index=True)


def run(scope, contract_path, mature_scope=None):
    contract = open_contract(contract_path)
    upstream = audit_upstream(scope, contract_path, mature_scope)
    if upstream['pending']:
        raise ValueError('Need both of the sealed source forecasts')
    proof = read(contract_path.with_name('origin.json'))
    receipt_path, actions_path = scope / RECEIPT, scope / OUTPUT
    receipt = read(receipt_path)
    origin = pd.Timestamp(upstream['origin_jst'])
    maturity = (origin + pd.Timedelta(days=min(HORIZONS))).tz_localize('Asia/Tokyo')
    expected = {str(path): contract['components']['buy'][k] for k, path in BUY_MODELS.items()}
    expected.update({str(scope/f'{k}_origin_predictions.joblib'): info['sha256']
                     for k, info in upstream['checks'].items()})
    for path in (contract_path, contract_path.with_name('origin.json'), scope/'scope.json',
                 Path(__file__).with_name('prospective_buy_forecasts.py')):
        expected[str(path)] = file_hash(path)
    if (receipt['status'] != 'forecast_before_outcomes_matured'
            or receipt['origin_jst'] != upstream['origin_jst']
            or not pd.Timestamp(proof['registered_at_utc']) <= pd.Timestamp(receipt['sealed_at_utc']) < maturity
            or receipt['observed_outcome_files_read'] != 0
            or receipt['input_sha256'] != expected
            or file_hash(actions_path) != receipt['actions_sha256']):
        raise ValueError('Buy receipt does not match the sealed origin data and policy inputs')
    check_hashes(expected)
    sealed = joblib.load(actions_path)
    validate_actions(sealed)
    if (len(sealed) != receipt['rows'] or not
            sealed.groupby(['profile', 'policy']).size().eq(receipt['aligned_rows_per_policy_and_profile']).all()):
        raise ValueError('Sealed action counts differ from their receipt')
    status = {'status': 'verified_sealed_actions', 'origin_jst': upstream['origin_jst'],
              'origin_receipt_sha256': file_hash(receipt_path), 'rows': len(sealed)}
    if mature_scope is None:
        return status
    dest = mature_scope/'frozen_round'/fingerprint('comparison', contract)[:20]
    report_path = dest/'report.json'
    report = read(report_path)
    if (upstream.get('status') != 'prospective_predictions_reproduced'
            or report['status'] != 'compared_not_promoted'
            or report['jst'][0] != upstream['origin_jst']
            or pd.Timestamp(report['jst'][1]) < pd.Timestamp(proof['earliest_result_jst'])):
        raise ValueError('Need the verified mature evaluation for this registered origin')
    paths = {str(dest/f'{name}.joblib'): report['policy_output_sha256'][name]
             for name in ('policies', 'direct_policy')}
    check_hashes(paths)
    normalized = read(mature_scope/'normalized_snapshots.json')
    check_hashes(normalized['files'])
    aliases = pair_identities([Path(normalized[k]) for k in ('source', 'target')])
    scored = score_actions(*(joblib.load(path) for path in paths))
    matched = match_actions(sealed, scored, aliases)
    check_hashes(paths)
    status.update(matched, status='prospective_buy_actions_reproduced',
                  comparison_sha256=file_hash(report_path))
    output = mature_scope/'prospective_buy_reproduction.json'
    if output.exists() and read(output) != status:
        raise ValueError('Do not overwrite a previous mature buy verification')
    if not output.exists():
        atomic_json(output, status)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--mature-scope', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.scope.resolve(), args.contract.resolve(),
                         args.mature_scope.resolve() if args.mature_scope else None), indent=2))
