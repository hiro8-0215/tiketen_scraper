"""Retrospective paired replay with newer manual metadata, no refit."""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np

import heldout_price_evaluation as evaluator
from provenance import digest, fingerprint, read_json, write_json


def compare_pairs(older, current):
    controls = ('logical_id', 'event_id', 'ticket_id', 'price', 'asof_ask', 'quantity',
                'asking_price_at_origin', 'past_event_median')
    a, b = (frame.set_index('logical_id', verify_integrity=True).sort_index()
            for frame in (older, current))
    if not a.index.equals(b.index) or a.empty:
        raise ValueError('Replay does not cover the same price cohort')
    for column in controls[1:]:
        if not a[column].equals(b[column]):
            raise ValueError(f'Control changed during metadata replay: {column}')
    out = {}
    for model in ('model16', 'model18', 'model18_refined'):
        pair = b[['event_id', 'price', model]].assign(previous=a[model])
        old = evaluator.metrics(a.price, a[model])
        new = evaluator.metrics(b.price, b[model])
        out[model] = {'before': old, 'after': new,
                      'changed_predictions': int((~np.isclose(a[model], b[model], rtol=0, atol=1e-6)).sum()),
                      'paired': evaluator.paired_mae_difference(pair, model, 'previous')}
    return out


def run(scope, bundle, baseline, output):
    recorded = read_json(bundle / 'report.json')
    newer = {k: bundle / f'master_{k}.csv' for k in ('tour', 'venue', 'artist')}
    h = {k: digest(p) for k, p in newer.items()}
    if h != recorded['contract']['new']:
        raise ValueError('Frozen manual bundle has changed')
    base_report = read_json(baseline / 'report.json')
    base_predictions = baseline / 'predictions.joblib'
    if (base_report['prediction_sha256'] != digest(base_predictions)
            or base_report['contract']['scope'] != digest(scope / 'scope.json')):
        raise ValueError('Frozen original report does not match the price inputs')
    spec = {'old_predictions': digest(base_predictions), 'manual_bundle': digest(bundle / 'report.json'),
            'new_manual': h, 'scope': digest(scope / 'scope.json'),
            'code': {p.name: digest(p) for p in (Path(__file__), Path(evaluator.__file__))}}
    destination = output / fingerprint(spec)[:20]
    if destination.exists():
        if read_json(destination / 'report.json')['contract'] != spec:
            raise ValueError('Prior replay does not match this replay specification')
        return destination
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='price_manual_replay_', dir=output) as tmp:
        scratch = Path(tmp)
        copied_scope = scratch / scope.name
        copied_scope.mkdir()
        for name in ('scope.json', 'price_cases.joblib', 'price_semantic_report.json'):
            shutil.copyfile(scope / name, copied_scope / name)
        with patch.object(evaluator, 'manual_inputs', return_value=newer), \
                patch.object(evaluator, 'SCOPE_ROOT', scratch):
            current_report = evaluator.evaluate(copied_scope)
        current, = (copied_scope / 'price_holdout').glob('*/predictions.joblib')
        if digest(current) != current_report['prediction_sha256']:
            raise ValueError('Replay output failed integrity check')
        for same in ('models', 'development_text_groups_sha256', 'scope', 'cache'):
            if base_report['contract'][same] != current_report['contract'][same]:
                raise ValueError(f'More than manual metadata changed: {same}')
        if any(digest(p) != h[k] for k, p in newer.items()):
            raise ValueError('Manual inputs changed during the replay')
        scores = compare_pairs(joblib.load(base_predictions), joblib.load(current))
        completed = scratch / 'report'
        completed.mkdir()
        write_json(completed / 'report.json', {
            'status': 'retrospective_no_refit_no_promotion', 'historical_availability_verified': False,
            'unchanged': ['model weights', 'scoring rows', 'semantics', 'legacy joins'],
            'rows': current_report['rows'], 'events': current_report['events'],
            'asking_price': current_report['metrics']['asking_price_at_origin']['all'],
            'models': scores, 'contract': spec,
        })
        completed.rename(destination)
    return destination


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for option in ('scope', 'bundle', 'baseline'):
        p.add_argument('--'+option, required=True, type=Path)
    p.add_argument('--output', type=Path, default=evaluator.V2 / 'manual_refresh_replay')
    args = p.parse_args()
    print(run(args.scope.resolve(), args.bundle.resolve(), args.baseline.resolve(), args.output.resolve()))
