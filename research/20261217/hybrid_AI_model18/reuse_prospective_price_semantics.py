"""Prepare mature price semantics without regenerating sealed source features."""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from prospective_price import SEMANTIC_FEATURES_FILE, digest, read_json, write_json
from verify_prospective_price import run as verify_sealed_prices
from fit_first_common import HORIZONS
from frozen_candidate_round import check_dates, check_hashes, open_contract
from holdout_semantic_scope import generate_price, read_scope


def combine(descriptions, sealed, legacy, checkpoint):
    """Sealed values win, even when their availability was explicitly false."""
    return {text: next(layer[text] for layer in (sealed, checkpoint, legacy) if text in layer)
            for text in descriptions if any(text in layer for layer in (sealed, checkpoint, legacy))}


def run(origin_scope, mature_scope, contract, batch):
    if batch < 1:
        raise ValueError('Batch size must be positive')
    verify_sealed_prices(origin_scope, contract)
    fixed = open_contract(contract)
    origin = read_json(contract.with_name('origin.json'))
    texts, plan = read_scope(mature_scope)
    if (plan['status'] != 'scoped' or plan['source'] != origin['snapshot']
            or plan['start_jst'] != origin['observed_origin_jst']
            or plan['contract'].get('price_label_days') != max(HORIZONS)
            or plan['contract']['manifests'].get(str(Path(plan['source'])/'snapshot_evidence.json'))
                != origin['snapshot_evidence_sha256']):
        raise ValueError('Use the mature price scope for this registered origin')
    endpoint = Path(plan['target'])/'snapshot_evidence.json'
    check_hashes(plan['contract']['manifests'])
    check_dates(fixed, pd.Timestamp(plan['start_jst']), pd.Timestamp(plan['end_jst']), read_json(endpoint))
    cache = mature_scope/'price_semantic_features.json'
    report = mature_scope/'price_semantic_report.json'
    if any((mature_scope/'price_holdout').glob('*/report.json')):
        raise FileExistsError('Do not change price features after scoring')
    origin_cache = origin_scope/'price_origin'/'price_semantic_features.json'
    proof = read_json(origin_cache.with_name('price_semantic_report.json'))
    dependencies = {**plan['contract']['manifests'], str(origin_cache): proof['sha256'],
                    str(SEMANTIC_FEATURES_FILE): digest(SEMANTIC_FEATURES_FILE)}
    check_hashes(dependencies)
    sealed = read_json(origin_cache)
    descriptions = texts['price']
    existing = read_json(cache) if cache.exists() else {}
    if any(text in existing and existing[text] != sealed[text]
           for text in set(descriptions) & sealed.keys()):
        raise ValueError('Existing mature features conflict with previously sealed price semantics')
    output = combine(descriptions, sealed, read_json(SEMANTIC_FEATURES_FILE), existing)
    tails = [text for text in descriptions if text not in sealed and
             not output.get(text, {}).get('semantic_available')]
    # Generate only in a staging cache. The frozen extractor's subset report
    # is not used as the combined scope's quality receipt.
    if tails:
        stage = mature_scope/'price_semantic_tail'
        stage.mkdir(exist_ok=True)
        generate_price(stage, tails, batch)
        values = read_json(stage/'price_semantic_features.json')
        output.update({text: values[text] for text in tails})
    check_hashes(dependencies)
    import workflow
    stage_cache = mature_scope/'combined_price_semantics.pending.json'
    write_json(stage_cache, output)
    with patch.object(workflow, 'SEMANTIC_FEATURES_FILE', stage_cache):
        summary, _ = workflow.semantics_check(pd.DataFrame({'raw_description': descriptions}))
    if errors := workflow.semantic_errors(summary):
        stage_cache.unlink()
        raise ValueError('; '.join(errors))
    stage_cache.replace(cache)
    write_json(report, {**summary, 'cache': str(cache), 'sha256': digest(cache), 'status': 'completed',
                        'prospective_seed_sha256': proof['sha256'],
                        'prospective_descriptions': sum(text in sealed for text in descriptions),
                        'missing_or_failed_unsealed_descriptions': len(tails)})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('origin-scope', 'mature-scope', 'contract'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    print(run(args.origin_scope.resolve(), args.mature_scope.resolve(),
              args.contract.resolve(), args.batch_size))
