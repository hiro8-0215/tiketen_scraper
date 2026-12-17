"""Create and verify the local preregistration and prospective origin schedule."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JST = timezone(timedelta(hours=9))
PROTOCOL = HERE / 'protocol_v1.json'
RECEIPT = HERE / 'artifacts/preregistered_v1.json'
BASELINE = {
    'model16_weights': 'hybrid_AI_model16/artifacts/model16.joblib',
    'model16_evaluation': 'hybrid_AI_model16/artifacts/evaluation_model16.json',
    'model16_training_entry': 'hybrid_AI_model16/train_model16.py',
    'model16_population': 'hybrid_AI_model16/artifacts/incremental_baseline_population.csv',
    'model16_oof': 'hybrid_AI_model16/artifacts/oof_predictions_model16.csv',
    'model18_weights': 'hybrid_AI_model18/artifacts_v2/backtest/9d565d7a2be7f4ff83d5/model18.joblib',
    'demand_comparators': 'decision_support_models/future_validation/artifacts/future_holdout_decision_models/62f317266bf18c873208/models.joblib',
    'alternative_comparators': 'decision_support_models/future_validation/artifacts/future_holdout_decision_models/fe5b08324a810f2d0bf0/models.joblib',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def timestamp(value):
    at = datetime.fromisoformat(value)
    if at.utcoffset() is None:
        raise ValueError('A timezone-aware observation timestamp is required')
    return at


def current_inputs(root, protocol):
    return {'protocol_sha256': sha(protocol),
            'baseline_sha256': {name: sha(root/f) for name, f in BASELINE.items()}}


def read_registration(path=RECEIPT, root=ROOT, protocol=PROTOCOL):
    r = read(path)
    if r['inputs'] != current_inputs(root, protocol):
        raise ValueError('The frozen acceptance protocol or a pinned comparison artifact has changed')
    baseline_proof = read(root/'hybrid_AI_model16/artifacts/incremental_baseline.json')
    if (r['inputs']['baseline_sha256']['model16_weights'] != baseline_proof['model_sha256']
            or r['inputs']['baseline_sha256']['model16_oof'] != baseline_proof['oof_sha256']):
        raise ValueError('The thesis baseline does not match its model/OOF receipt')
    return r


def register(path=RECEIPT, root=ROOT, protocol=PROTOCOL):
    if path.exists():
        return read_registration(path, root, protocol)
    now = datetime.now(JST)
    contract = read(protocol)
    result = {'protocol_id': contract['id'], 'registered_at': now.isoformat(),
              'inputs': current_inputs(root, protocol),
              'state': 'criteria_only_candidate_and_origins_not_registered'}
    proof = read(root/'hybrid_AI_model16/artifacts/incremental_baseline.json')
    hashes = result['inputs']['baseline_sha256']
    if hashes['model16_weights'] != proof['model_sha256'] or hashes['model16_oof'] != proof['oof_sha256']:
        raise ValueError('Refuse to register an inconsistent thesis baseline')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return result


def validate_schedules(freeze_at, origins, protocol):
    """No scored labels are needed to validate the final test schedule."""
    require = protocol['final_design']['minimum_nonoverlapping_origins']
    days = max(protocol['allowed_horizons_days'])
    start = timestamp(freeze_at)
    development_end = timestamp(protocol['development_observations_through_jst'])
    if start <= development_end or len(origins) < require:
        raise ValueError('Freeze the selected candidate before at least five fresh origins')
    points = list(map(timestamp, origins))
    if points != sorted(set(points)):
        raise ValueError('Origins must be ordered and distinct')
    if points[0] <= start or any(b-a < timedelta(days=days) for a, b in zip(points, points[1:])):
        raise ValueError('Origin must be after freeze; full outcome windows must not overlap')
    return [p + timedelta(days=days) for p in points]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'verify'))
    args = parser.parse_args()
    print(json.dumps((register if args.stage == 'register' else read_registration)(), indent=2))
