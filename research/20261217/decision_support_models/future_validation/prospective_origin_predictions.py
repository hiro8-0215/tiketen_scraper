"""Prepare a source-only semantic cache and frozen forecasts before results exist."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import pandas as pd

from evaluate_frozen_holdout import (DECISION, MODEL_DIRS, bridge_prices, load_recipe, manual_paths,
                                    predicts, source_features)
from fit_first_common import HORIZONS
from fit_first_worker import atomic_joblib
from frozen_candidate_round import MODELS, REF, USED, open_contract
from holdout_endpoint_audit import fresh_active
from holdout_semantic_scope import ARTIFACTS, HERE, ROOT, generate_decision, read_scope
from progress import atomic_json
from register_candidate_origin import verify_registered
from snapshot_inputs import canonical_frame, load_raw, prepare_snapshot
from stage_cache import file_hash, fingerprint


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def hash_text(value):
    return hashlib.sha256(value.strip().encode('utf-8')).hexdigest()


def seed_caches():
    paths = [ROOT / 'semantic_feature_data/semantic_features.csv']
    for proof in USED:
        folder = proof.parent
        read_scope(folder)
        meta = read(folder / 'decision_semantic_report.json')
        cache = folder / 'decision_semantic_features.csv'
        if (meta['status'] != 'completed' or not meta['quality_gate_passed']
                or meta['sha256'] != file_hash(cache)):
            raise ValueError('A previously verified semantic cache cannot be reused')
        paths.append(cache)
    return paths


def plan_source(contract, source):
    registered = verify_registered(contract, source)
    manifest = source / 'snapshot_evidence.json'
    snapshot = canonical_frame(load_raw(source))
    origin = pd.Timestamp(registered['observed_origin_jst'])
    rows = fresh_active(snapshot, origin)
    descriptions = sorted(set(rows.raw_description.fillna('').astype(str).str.strip()) | {''},
                          key=lambda v: (len(v), v))
    caches = seed_caches()
    reusable = set()
    for cache in caches:
        values = pd.read_csv(cache, dtype={'text_hash': str}, usecols=['text_hash','semantic_source'])
        reusable.update(values.loc[values.semantic_source.ne('parse_error'), 'text_hash'])
    key = {'contract': file_hash(contract), 'registration': file_hash(contract.with_name('origin.json')),
           'source': file_hash(manifest), 'code': file_hash(Path(__file__)), 'origin_only': True}
    folder = ARTIFACTS / ('origin_only_'+fingerprint('prospective_input', key)[:20])
    if folder.exists():
        _, old = read_scope(folder)
        if old['contract'] != key:
            raise ValueError('Existing prospective scope belongs to different source inputs')
        return folder
    folder.mkdir(parents=True, exist_ok=False)
    source_normal = prepare_snapshot(source, folder / 'normalized_source')
    file = folder / 'descriptions.json'
    atomic_json(file, {'decision': descriptions})
    atomic_json(folder / 'scope.json', {'contract': key, 'source': str(source), 'status': 'source_only',
                'origin_registration': str(contract.with_name('origin.json')),
                'start_jst': str(origin), 'earliest_result_jst': registered['earliest_result_jst'],
                'outputs': {file.name: file_hash(file)}, 'source_active_rows': len(rows),
                'decision_unique_descriptions': len(descriptions),
                'missing_before_legacy_seed': sum(hash_text(s) not in reusable for s in descriptions if s),
                'normalized': str(source_normal),
                'normalized_hashes': {str(p): file_hash(p) for p in source_normal.iterdir() if p.is_file()}})
    return folder


def read_source(folder, contract):
    model_contract = open_contract(contract)
    texts, plan = read_scope(folder)
    reg = contract.with_name('origin.json')
    maturity = pd.Timestamp(plan['earliest_result_jst']).tz_localize('Asia/Tokyo')
    if (plan['status'] != 'source_only' or plan['contract']['contract'] != file_hash(contract)
            or plan['contract']['registration'] != file_hash(reg)
            or plan['contract']['source'] != file_hash(Path(plan['source'])/'snapshot_evidence.json')
            or plan['start_jst'] != read(reg)['observed_origin_jst']
            or pd.Timestamp.now(tz='UTC') >= maturity):
        raise ValueError('Need the registered, still prospective source-only scope')
    normalized = Path(plan['normalized'])
    if (normalized.parent != folder or set(plan['normalized_hashes']) !=
            {str(p) for p in normalized.iterdir() if p.is_file()}
            or any(file_hash(p) != v for p,v in plan['normalized_hashes'].items())):
        raise ValueError('The normalized origin no longer matches its original receipt')
    return texts['decision'], plan, model_contract


def generate(folder, contract, batch):
    if batch < 1:
        raise ValueError('Batch size must be positive')
    descriptions, _, _ = read_source(folder, contract)
    local = folder / 'decision_semantic_features.csv'
    if not local.exists():
        keys = {hash_text(value) for value in descriptions}
        parts = []
        for cache in seed_caches():
            rows = pd.read_csv(cache, dtype={'text_hash': str})
            parts.append(rows.loc[rows.text_hash.isin(keys) & rows.semantic_source.ne('parse_error')])
        temporary = local.with_suffix('.csv.tmp')
        pd.concat(parts, ignore_index=True).drop_duplicates('text_hash', keep='last').to_csv(temporary, index=False)
        temporary.replace(local)
    generate_decision(folder, descriptions, batch)
    _, plan, _ = read_source(folder, contract)
    return {'scope': str(folder), 'source': plan['source'], 'semantics': str(folder / 'decision_semantic_report.json')}


def forecast(folder, contract, kind):
    _, plan, fixed = read_source(folder, contract)
    source, origin = Path(plan['normalized']), pd.Timestamp(plan['start_jst'])
    files = {name: folder / name for name in ('decision_semantic_features.csv', 'decision_semantic_manifest.json')}
    check = read(folder / 'decision_semantic_report.json')
    if not check['quality_gate_passed'] or check['sha256'] != file_hash(files['decision_semantic_features.csv']):
        raise ValueError('Verified source-only semantic features are required')
    manual = manual_paths()
    sys.path.insert(0, str(DECISION / MODEL_DIRS[kind]))
    if kind == 'bridge':
        bridge_prices(source, folder, files, origin, manual, REF)
        return {'bridge': str(folder / 'holdout_fair_price.json')}
    frozen, meta = load_recipe(MODELS[kind], kind, origin)
    if meta['model_sha256'] != fixed['components'][kind]['sha256']:
        raise ValueError('Source-time prediction would use unregistered weights')
    frame = source_features(kind, source, folder, files, origin, manual)
    probabilities = predicts(kind, frame, frozen, HORIZONS)
    base = frame[['ticket_id','event_id','landmark_at','price']].copy()
    if kind == 'demand':
        base[['fair_price','market_price_q25']] = frame[['fair_price','market_price_q25']]
    outputs = []
    for name, values in probabilities.items():
        columns = ['p_active','p_sold','p_deleted'] if kind == 'demand' else ['p_alternative']
        for i,h in enumerate(HORIZONS):
            part = base.assign(horizon_days=h, recipe=name)
            part[columns] = values[:,i,:] if kind == 'demand' else values[:,i,None]
            outputs.append(part)
    rows = pd.concat(outputs, ignore_index=True)
    if rows.duplicated(['ticket_id','event_id','landmark_at','horizon_days','recipe']).any():
        raise ValueError('Duplicate prospective forecast keys')
    read_source(folder, contract)
    output, report = folder / f'{kind}_origin_predictions.joblib', folder / f'{kind}_origin_report.json'
    if report.exists() or output.exists():
        raise FileExistsError('A prospective prediction has already been sealed; do not overwrite it')
    atomic_joblib(rows, output)
    atomic_json(report, {'status':'forecast_before_outcomes_matured', 'origin_jst': str(origin),
                        'sealed_at_utc': str(pd.Timestamp.now(tz='UTC')), 'model_sha256': meta['model_sha256'],
                        'semantic_sha256': check['sha256'], 'scope_sha256': file_hash(folder/'scope.json'),
                        'observed_outcome_files_read': 0, 'rows': len(rows), 'predictions_sha256': file_hash(output)})
    return {'kind':kind, 'rows':len(rows), 'report':str(report)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path, required=True)
    sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--source', type=Path, required=True)
    p = sub.add_parser('generate')
    p.add_argument('--scope', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p = sub.add_parser('predict')
    p.add_argument('--scope', type=Path, required=True)
    p.add_argument('--kind', choices=('bridge','demand','alternative'), required=True)
    args = parser.parse_args()
    contract = args.contract.resolve()
    if args.mode == 'prepare':
        result = {'scope': str(plan_source(contract, args.source.resolve()))}
    elif args.mode == 'generate':
        result = generate(args.scope.resolve(), contract, args.batch_size)
    else:
        result = forecast(args.scope.resolve(), contract, args.kind)
    print(json.dumps(result, ensure_ascii=False))
