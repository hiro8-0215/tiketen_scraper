"""Immutable Model16 references and input manifests for Model17 experiments."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import ROOT, MODEL_DIR, SEMANTIC_FEATURES_FILE

V2_DIR = MODEL_DIR / 'artifacts_v2'
REFERENCE_FILES = ('model16.joblib', 'evaluation_model16.json', 'incremental_baseline.json',
                   'incremental_baseline_population.csv', 'oof_predictions_model16.csv')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    return str(value)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def save_joblib(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.joblib')
    joblib.dump(value, tmp)
    os.replace(tmp, path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(json_value(value), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def input_manifest():
    files = list((ROOT / 'tiketen_date_data').glob('data_*/*_master.csv'))
    files += list((ROOT / '手動_data').glob('*.csv'))
    files += list(MODEL_DIR.glob('*.py')) + [SEMANTIC_FEATURES_FILE]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files) if p.exists()}


def resolve_source(choice='legacy'):
    if choice == 'current':
        return ROOT / 'hybrid_AI_model16' / 'artifacts'
    if choice != 'legacy':
        return Path(choice).resolve()
    old = read_json(MODEL_DIR / 'artifacts' / 'candidate.manifest.json')
    manifest = {k.replace('\\', '/'): v for k, v in old['input_manifest'].items()}
    expected = manifest['hybrid_AI_model16/artifacts/model16.joblib']
    candidates = [ROOT / 'hybrid_AI_model16' / 'artifacts']
    candidates += sorted((ROOT / 'hybrid_AI_model16' / 'artifacts_history').glob('*'))
    for folder in candidates:
        file = folder / 'model16.joblib'
        if file.exists() and digest(file) == expected:
            return folder
    raise FileNotFoundError('The Model16 matching the old Model17 manifest is missing. Specify --reference explicitly.')


def reference(choice='legacy', freeze=False):
    source = resolve_source(choice)
    baseline = read_json(source / 'incremental_baseline.json')
    report = read_json(source / 'evaluation_model16.json')
    hashes = {name: digest(source / name) for name in REFERENCE_FILES}
    if hashes['model16.joblib'] != baseline['model_sha256']:
        raise ValueError('Model16 model/baseline hash mismatch')
    if report['dataset_fingerprint'] != baseline['dataset_fingerprint']:
        raise ValueError('Model16 baseline/report population mismatch')
    if hashes['oof_predictions_model16.csv'] != baseline['oof_sha256']:
        raise ValueError('Model16 OOF/baseline hash mismatch')
    population = pd.read_csv(source / 'incremental_baseline_population.csv', dtype={'ticket_id': str, 'logical_ticket_id': str})
    oof = pd.read_csv(source / 'oof_predictions_model16.csv', usecols=['ticket_id'], dtype=str)
    if len(population) != baseline['training_rows'] or set(population.ticket_id) != set(oof.ticket_id):
        raise ValueError('Model16 baseline population does not match verified OOF rows')
    folder = source
    if freeze:
        folder = V2_DIR / 'references' / fingerprint(hashes)[:20]
        folder.mkdir(parents=True, exist_ok=True)
        for name in REFERENCE_FILES:
            target = folder / name
            if not target.exists():
                tmp = target.with_suffix(target.suffix + '.tmp')
                shutil.copy2(source / name, tmp)
                os.replace(tmp, target)
            if digest(target) != hashes[name]:
                raise ValueError(f'Frozen reference was modified: {target}')
        write_json(folder / 'manifest.json', {'source': str(source), 'sha256': hashes})
    payload = joblib.load(folder / 'model16.joblib')
    active = [n for n, w in zip(payload['expert_order'], payload['weights']) if w > 1e-8]
    if not set(active) <= {'lgbm_log_mae', 'catboost_raw_mae', 'lgbm_raw_mape'}:
        raise ValueError(f'Unsupported active Model16 experts: {active}; reference cannot be approximated silently')
    return {'folder': folder, 'baseline': baseline, 'report': report,
            'payload': payload, 'hashes': hashes, 'population': population}
