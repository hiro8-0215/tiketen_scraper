"""Plan target-free holdout descriptions; build only isolated semantic caches."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import pandas as pd

from fit_first_worker import atomic_joblib
from fit_first_common import HORIZONS
from holdout_endpoint_audit import fresh_active, materialize
from observation import snapshot_end
from progress import atomic_json
from stage_cache import file_hash, fingerprint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = HERE / 'artifacts' / 'future_holdout_semantics'
MODEL18 = ROOT / 'hybrid_AI_model18'
BUILDER = HERE.parent / 'semantic_data_builder'


def target_price_cases(active, target, start, end):
    """Keep sale outcomes separate from the version visible at prediction."""
    target = target.loc[target.status.eq('sold') & target.observation_state.eq('sold_confirmed')
                        & target.sold_at_source.eq('transition_observed')
                        & target.sold_at.gt(start) & target.sold_at.le(end)]
    target = target[['logical_id', 'price', 'quantity', 'sold_at']].rename(columns={
        'price': 'observed_sold_price', 'quantity': 'observed_sold_quantity',
        'sold_at': 'label_observed_at'})
    candidates = active.merge(target, on='logical_id', validate='one_to_one')
    valid = (pd.to_numeric(candidates.price, errors='coerce').gt(0)
             & pd.to_numeric(candidates.observed_sold_price, errors='coerce').gt(0)
             & candidates.raw_description.fillna('').str.strip().ne(''))
    return candidates.loc[valid].copy()


def decision_scope(active, source, target, start, days):
    limit = start + pd.Timedelta(days=days)
    # Include all target candidate descriptions which can participate in a
    # short-window label. Censoring/quantity/prices remain the labeler's job.
    arriving = target.loc[~target.logical_id.isin(source.logical_id)
                         & target.first_observed_at.gt(start)
                         & target.first_observed_at.le(limit)
                         & target.event_id.isin(active.event_id)]
    return arriving


def plan(source, target, days, *, price_days=None):
    if days not in HORIZONS:
        raise ValueError('Unsupported alternative label horizon')
    if price_days is not None and price_days not in HORIZONS:
        raise ValueError('Unsupported price label horizon')
    guards = {str(folder / 'snapshot_evidence.json'): file_hash(folder / 'snapshot_evidence.json')
              for folder in (source, target)}
    contract = {'manifests': guards, 'alternative_label_days': days,
                'code_sha256': file_hash(Path(__file__))}
    if price_days is not None:
        contract['price_label_days'] = price_days
    folder = ARTIFACTS / fingerprint('future_holdout_semantic_scope', contract)[:20]
    sources, targets, _ = materialize(source, target)
    start, end = snapshot_end(sources), snapshot_end(targets)
    if pd.isna(start) or pd.isna(end) or start + pd.Timedelta(days=max(days, price_days or days)) > end:
        raise ValueError('The scoped alternative label window is not mature')
    if folder.exists():
        _, prior = read_scope(folder)
        if (prior['contract'] != contract or prior['start_jst'] != str(start)
                or prior['end_jst'] != str(end)):
            raise ValueError('Existing semantic scope belongs to different inputs')
        return folder
    initial = fresh_active(sources, start)
    price_end = end if price_days is None else start + pd.Timedelta(days=price_days)
    prices = target_price_cases(initial, targets, start, price_end)
    arrivals = decision_scope(initial, sources, targets, start, days)
    text_from = lambda part: part.raw_description.fillna('').astype(str)
    price_text = sorted(set(text_from(prices)), key=lambda s: (len(s), s))
    source_text = set(text_from(initial).str.strip()) | {''}
    arrival_text = set(text_from(arrivals).str.strip())
    decision_text = sorted(source_text | arrival_text, key=lambda s: (len(s), s))
    if any(file_hash(p) != value for p, value in guards.items()):
        raise ValueError('Input manifest changed during scope planning')
    folder.mkdir(parents=True, exist_ok=False)
    print(f'Scope directory: {folder}', flush=True)
    price_case_path, texts_path = folder / 'price_cases.joblib', folder / 'descriptions.json'
    atomic_joblib(prices, price_case_path)
    atomic_json(texts_path, {'price': price_text, 'decision': decision_text})
    base_price = MODEL18 / 'artifacts' / 'semantic_features.json'
    base_decision = ROOT / 'semantic_feature_data' / 'semantic_features.csv'
    price_cache = json.loads(base_price.read_text(encoding='utf-8'))
    cache = pd.read_csv(base_decision, usecols=['text_hash','semantic_source'], dtype=str)
    reusable = set(cache.loc[cache.semantic_source.ne('parse_error'), 'text_hash'])
    hashed = lambda text: hashlib.sha256(text.encode('utf-8')).hexdigest()
    report = {'status': 'scoped', 'contract': contract, 'start_jst': str(start), 'end_jst': str(end),
              'source': str(source), 'target': str(target),
              'price_rows': len(prices), 'price_descriptions': len(price_text),
              'price_missing_or_unavailable': sum(not price_cache.get(t, {}).get('semantic_available')
                                                  for t in price_text),
              'source_active_rows': len(initial), 'source_active_descriptions': len(source_text),
              'target_short_window_candidate_rows': len(arrivals),
              'target_short_window_candidate_descriptions': len(arrival_text),
              'decision_unique_descriptions': len(decision_text),
              'decision_missing_or_unavailable': sum(hashed(t) not in reusable for t in decision_text if t),
              'outputs': {p.name: file_hash(p) for p in [price_case_path, texts_path]}}
    atomic_json(folder / 'scope.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return folder


def read_scope(folder):
    if not folder.is_relative_to(ARTIFACTS) or folder == ARTIFACTS:
        raise ValueError('Semantic output must remain in an isolated future_holdout_semantics run')
    plan = json.loads((folder / 'scope.json').read_text(encoding='utf-8'))
    for name, digest in plan['outputs'].items():
        if file_hash(folder / name) != digest:
            raise ValueError(f'Scope inputs changed: {name}')
    return json.loads((folder / 'descriptions.json').read_text(encoding='utf-8')), plan


def generate_price(folder, descriptions, batch):
    sys.path.insert(0, str(MODEL18))
    import extract_semantics as extractor
    import workflow
    local = folder / 'price_semantic_features.json'
    original = extractor.SEMANTIC_FEATURES_FILE
    original_hash = file_hash(original)
    if not local.exists():
        seed = json.loads(original.read_text(encoding='utf-8'))
        atomic_json(local, {d: seed[d] for d in descriptions if d in seed})
    rows = pd.DataFrame({'raw_description': descriptions})
    flags = [extractor.__file__, '--batch-size', str(batch), '--retry-failed']
    with patch.object(extractor, 'SEMANTIC_FEATURES_FILE', local), \
         patch.object(workflow, 'SEMANTIC_FEATURES_FILE', local), \
         patch.object(extractor, 'preparation_rows', lambda _: rows), \
         patch.object(sys, 'argv', flags):
        extractor.main()
        report, _ = workflow.semantics_check(rows)
        if workflow.semantic_errors(report):
            raise ValueError('Isolated price JSON has not met its quality gate')
    if file_hash(original) != original_hash:
        raise ValueError('Original price semantic cache changed during extraction')
    report.update({'cache': str(local), 'sha256': file_hash(local), 'status': 'completed'})
    atomic_json(folder / 'price_semantic_report.json', report)


def generate_decision(folder, descriptions, batch, seed_scope=None):
    sys.path.insert(0, str(BUILDER))
    import extract_semantic_json as extractor
    from schema import text_hash
    local = folder / 'decision_semantic_features.csv'
    manifest = folder / 'decision_semantic_manifest.json'
    original = extractor.OUTPUT_FILE
    original_hash = file_hash(original)
    frame = pd.DataFrame({'description': descriptions})
    frame['text_hash'] = frame.description.map(text_hash)
    frame.attrs['snapshot_dir'] = str(folder)
    if not local.exists():
        seed = pd.read_csv(original, dtype={'text_hash': str})
        if seed_scope is not None:
            read_scope(seed_scope)
            prior_path = seed_scope / 'decision_semantic_features.csv'
            prior = json.loads((seed_scope / 'decision_semantic_report.json').read_text(encoding='utf-8'))
            if prior['status'] != 'completed' or not prior['quality_gate_passed'] or file_hash(prior_path) != prior['sha256']:
                raise ValueError('The additional semantic seed is not a verified completed cache')
            extra = pd.read_csv(prior_path, dtype={'text_hash': str})
            extra = extra.loc[extra.semantic_source.ne('parse_error')]
            seed = pd.concat([seed, extra], ignore_index=True).drop_duplicates('text_hash', keep='last')
        temporary = local.with_suffix('.csv.tmp')
        seed.loc[seed.text_hash.isin(frame.text_hash)].to_csv(temporary, index=False)
        temporary.replace(local)
    with patch.object(extractor, 'OUTPUT_DIR', folder), \
         patch.object(extractor, 'OUTPUT_FILE', local), \
         patch.object(extractor, 'MANIFEST_FILE', manifest), \
         patch.object(extractor, 'FAILURE_LOG_FILE', folder / 'decision_semantic_failures.jsonl'), \
         patch.object(extractor, 'load_descriptions', lambda _: (frame, len(frame))):
        report = extractor.extract(batch_size=batch)
    if not report['quality_gate_passed'] or file_hash(original) != original_hash:
        raise ValueError('Isolated decision JSON failed its quality or immutability gate')
    report.update({'cache': str(local), 'sha256': file_hash(local), 'status': 'completed'})
    atomic_json(folder / 'decision_semantic_report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prepare = sub.add_parser('plan')
    prepare.add_argument('--source', type=Path, required=True)
    prepare.add_argument('--target', type=Path, required=True)
    prepare.add_argument('--alternative-days', type=int, default=3, choices=HORIZONS)
    generate = sub.add_parser('generate')
    generate.add_argument('--scope', type=Path, required=True)
    generate.add_argument('--kind', choices=('price', 'decision'), required=True)
    generate.add_argument('--batch-size', type=int, default=8)
    generate.add_argument('--decision-seed-scope', type=Path,
                          help='Reuse successful decision semantics from a verified earlier holdout')
    args = parser.parse_args()
    if args.mode == 'plan':
        plan(args.source.resolve(), args.target.resolve(), args.alternative_days)
    else:
        if args.batch_size < 1:
            parser.error('--batch-size must be positive')
        folder = args.scope.resolve()
        texts, _ = read_scope(folder)
        if args.kind == 'price':
            if args.decision_seed_scope:
                parser.error('--decision-seed-scope applies only to decision semantics')
            generate_price(folder, texts['price'], args.batch_size)
        else:
            seed = args.decision_seed_scope.resolve() if args.decision_seed_scope else None
            generate_decision(folder, texts['decision'], args.batch_size, seed)
