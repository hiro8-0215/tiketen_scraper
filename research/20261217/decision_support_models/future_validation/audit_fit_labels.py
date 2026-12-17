"""Recheck prepared evidence labels without fitting, LLM or Model16 inference."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import joblib
import pandas as pd
from fit_first_common import cohort_audit, aligned_audit
from prepare_retraining import physical_cohorts, verify_inputs
from snapshot_inputs import pair_identities
from stage_cache import file_hash
from stage_process import run_stage
from progress import atomic_json
from observation import read_snapshot, snapshot_end, coverage_records, inventory_poll_complete

HERE = Path(__file__).resolve().parent


def select_prepared(target, artifacts=None):
    """Select only the latest completed preparation for the explicit target."""
    choices = []
    for folder in (artifacts or HERE / 'artifacts').glob('fit_first_inputs_*'):
        path = folder / 'manifest.json'
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding='utf-8'))
        if meta.get('status') == 'completed' and Path(meta.get('target', '')).resolve() == target.resolve():
            choices.append(folder)
    if not choices:
        raise ValueError('指定データの完了済み入力準備がありません: ' + str(target))
    return max(choices, key=lambda folder: folder.name)


def inventory_gaps(source, target, horizons=(1,3,5,7)):
    raw = read_snapshot(source)
    moment = snapshot_end(raw)
    records = coverage_records([source, target])
    output = {}
    for event in sorted(raw.event_id.dropna().unique()):
        times = sorted(set(pd.Timestamp(r['observed_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
                           for r in records if r.get('event_id') == event and inventory_poll_complete(r)))
        issues = {}
        for h in horizons:
            deadline = moment + pd.Timedelta(days=h)
            left, right = [t for t in times if t <= moment], [t for t in times if t >= deadline]
            if not left or not right:
                issues[str(h)] = {'reason':'missing_start_or_end_poll'}
                continue
            chain = [t for t in times if left[-1] <= t <= right[0]]
            gaps = [(a,b) for a,b in zip(chain,chain[1:]) if b-a > pd.Timedelta(hours=2)]
            if gaps:
                issues[str(h)] = {'reason':'over_2h_gap', 'gaps':[
                    {'start_jst':str(a), 'end_jst':str(b), 'minutes':(b-a).total_seconds()/60}
                    for a,b in gaps]}
        if issues:
            output[event] = issues
    return output


def audit(prepared, output):
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'completed':
        raise ValueError('Need completed input preparation')
    # Label-code changes are intentional; CSV/manual/semantic/Model16 versions
    # and every frozen input must still be exactly the prepared versions.
    changed_labels = {'alternative_labels.py', 'observation.py', 'snapshot_worker.py', 'fit_first_common.py', 'fit_first_runner.py'}
    original = {p: h for p, h in manifest['input_hashes'].items()
                if not (Path(p).parent == HERE and (Path(p).name in changed_labels or Path(p).name.startswith('test_')))}
    verify_inputs(original)
    frozen = {}
    for kind in ('demand', 'alternative'):
        path = prepared / f'{kind}_observed.joblib'
        meta = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
        frozen.update(meta['input_hashes'])
        if file_hash(path) != meta['frame_sha256']:
            raise ValueError('Prepared frame hash mismatch: ' + str(path))
    verify_inputs(frozen)
    output.mkdir(parents=True, exist_ok=False)
    sources = [prepared / f'inputs/source_{i}' for i in range(len(manifest['sources']))]
    target = prepared / 'inputs/target'
    identities = pair_identities([*sources, target])
    frames, details = [], []
    for i, source in enumerate(sources):
        frame_path = output / f'alternative_cohort_{i}.joblib'
        csv = output / f'alternative_{i}.csv'
        run_stage([sys.executable, '-u', '-X', 'utf8', str(HERE / 'snapshot_worker.py'),
                   '--kind', 'alternative', '--source', str(source), '--target', str(target),
                   '--prices', str(prepared / f'prices_{i}.csv'), '--labels-only',
                   '--export-frame', str(frame_path), '--output', str(csv)], HERE, output / 'run.log')
        frame = joblib.load(frame_path)
        frame.attrs = {}
        frames.append(frame)
        details.append(json.loads(csv.with_suffix('.audit.json').read_text(encoding='utf-8')))
    alternative = physical_cohorts(pd.concat(frames, ignore_index=True), identities)
    demand = joblib.load(prepared / 'demand_observed.joblib')
    demand.attrs = {}
    reports = {'demand': cohort_audit(demand, 'demand'),
               'alternative': cohort_audit(alternative, 'alternative')}
    aligned = aligned_audit(reports)
    verify_inputs(original)
    verify_inputs(frozen)
    result = {'training_executed': False, 'llm_executed': False, 'model16_inference_executed': False,
              'prepared': str(prepared), 'models': reports, 'aligned_policy_rows': aligned,
              'label_evidence': details, 'source_and_model_hashes_unchanged': True,
              'inventory_coverage_issues': [inventory_gaps(source, target) for source in sources],
              'ok': all(r['ok'] for r in reports.values()) and aligned['ok'],
              'label_code_hashes': {str(HERE / name): file_hash(HERE / name) for name in
                                    ['alternative_labels.py', 'observation.py', 'snapshot_worker.py', 'fit_first_common.py']}}
    atomic_json(output / 'readiness.json', result)
    for kind, report in reports.items():
        for h, part in report['horizons'].items():
            print(f'{kind} {h}d: rows={part.get("rows",0)}, classes={part.get("classes",{})}, ok={part["ok"]}', flush=True)
    print('Buy shared rows: ' + str(aligned['rows']), flush=True)
    if not result['ok']:
        print('学習は開始していません。クラス不足の期間は、同じ一括学習を繰り返しても解消しません。', flush=True)
    print('Report: ' + str(output / 'readiness.json'), flush=True)
    # This entry point diagnoses readiness, it does not assert that training
    # can begin. A completed diagnostic with readiness=false is not a crash.
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepared', type=Path)
    group.add_argument('--data-dir', type=Path, help='Latest completed preparation of this exact target; no fallback to another date')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or HERE / 'artifacts' / ('label_audit_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    prepared = args.prepared or select_prepared(args.data_dir)
    raise SystemExit(audit(prepared.resolve(), output.resolve()))
