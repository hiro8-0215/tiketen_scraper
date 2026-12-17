"""Register a future outcome cohort before its evaluation window has ended."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import pandas as pd

from capture_future_holdout import REPOSITORY
from frozen_candidate_round import DAYS, open_contract, read
from holdout_endpoint_audit import fresh_active
from observation import coverage_records, snapshot_end
from progress import atomic_json
from snapshot_inputs import canonical_frame, load_raw
from stage_cache import file_hash


def record_origin(contract, cutoff_after, snapshot, observed_commit, now):
    proof_path = snapshot / 'snapshot_evidence.json'
    proof = read(proof_path)
    digest = file_hash(proof_path)
    commit = proof.get('commit', '')
    if (proof['schema'] != 'git_snapshot_evidence_v1' or proof['repository'] != REPOSITORY
            or not re.fullmatch(r'[0-9a-f]{40}', commit)):
        raise ValueError('Need an exact, verified repository snapshot')
    if {p.name for p in snapshot.glob('observation_*.jsonl')} != {
            n for n in proof['evidence_hashes'] if n.startswith('observation_')}:
        raise ValueError('Origin observations differ from the certified file set')
    frame = canonical_frame(load_raw(snapshot))
    start = snapshot_end(frame)
    if pd.isna(start) or start <= pd.Timestamp(cutoff_after):
        raise ValueError('Origin overlaps the previously inspected outcome periods')
    maturity = start + pd.Timedelta(days=DAYS)
    start_utc = start.tz_localize('Asia/Tokyo').tz_convert('UTC')
    if (observed_commit.tzinfo is None or now.tzinfo is None
            or not start_utc <= observed_commit <= now < maturity.tz_localize('Asia/Tokyo')):
        raise ValueError('Cannot register prospectively: commit, observation and maturity are not ordered')
    recorded = coverage_records([snapshot])
    recent = [r for r in recorded if r.get('observed_at_utc') and
              start_utc-pd.Timedelta(hours=2) <= pd.Timestamp(r['observed_at_utc']) <= observed_commit]
    fresh = fresh_active(frame, start)
    if not recent or fresh.empty or file_hash(proof_path) != digest:
        raise ValueError('Origin has no recent inventory evidence or changed while reading')
    return {'status': 'registered_before_outcomes_matured', 'contract_sha256': file_hash(contract),
            'snapshot': str(snapshot), 'snapshot_evidence_sha256': digest, 'commit': commit,
            'commit_url': f'https://github.com/{REPOSITORY}/commit/{commit}',
            'commit_saved_at_utc': str(observed_commit.tz_convert('UTC')),
            'registered_at_utc': str(now.tz_convert('UTC')), 'observed_origin_jst': str(start),
            'earliest_result_jst': str(maturity), 'origin_utc_day': start_utc.date().isoformat(),
            'fresh_active_listings': len(fresh), 'fresh_active_events': int(fresh.event_id.nunique()),
            'recent_poll_records': len(recent),
            'result_selection': 'Use the first verified saved version with a mature seven-day observation time. '
                                'Report insufficient coverage; do not replace this origin based on outcomes.'}


def register(contract, snapshot, observed_commit):
    fixed = open_contract(contract)
    path = contract.with_name('origin.json')
    if path.exists():
        stored = read(path)
        verify_registered(contract, snapshot)
        if pd.Timestamp(stored['commit_saved_at_utc']) != observed_commit:
            raise ValueError('Registered commit timestamp may not change')
        return stored
    out = record_origin(contract, fixed['origin_strictly_after_jst'], snapshot, observed_commit,
                        now=pd.Timestamp.now(tz='UTC'))
    # The path is immutable between repeated calls. Refuse overwriting a
    # simultaneously written registration in this single-run tool.
    if path.exists():
        raise FileExistsError('An origin was concurrently registered')
    atomic_json(path, out)
    return out


def verify_registered(contract, snapshot):
    open_contract(contract)
    stored = read(contract.with_name('origin.json'))
    proof = snapshot / 'snapshot_evidence.json'
    if (stored['status'] != 'registered_before_outcomes_matured' or Path(stored['snapshot']) != snapshot
            or stored['contract_sha256'] != file_hash(contract)
            or stored['snapshot_evidence_sha256'] != file_hash(proof)
            or stored['commit'] != read(proof)['commit']
            or pd.Timestamp(stored['earliest_result_jst']) !=
               pd.Timestamp(stored['observed_origin_jst']) + pd.Timedelta(days=DAYS)):
        raise ValueError('Use the prospectively registered origin and its unmodified evidence')
    actual = snapshot_end(load_raw(snapshot))
    if actual != pd.Timestamp(stored['observed_origin_jst']):
        raise ValueError('The registered origin observation time changed')
    return stored


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--register-commit-time')
    action.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    contract, source = args.contract.resolve(), args.source.resolve()
    print(json.dumps(verify_registered(contract, source) if args.verify else
          register(contract, source, pd.Timestamp(args.register_commit_time)), indent=2))
