"""Run only ready, unscored steps of the frozen November holdout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from holdout_semantic_scope import read_scope, MODEL18, HERE
from stage_cache import file_hash


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_output(report, payload, key):
    if not report.exists():
        return False
    metadata = read(report)
    if file_hash(payload) != metadata[key]:
        raise ValueError(f'Existing report does not verify its output: {report}')
    return True


def run_step(script, scope, flags):
    cmd = [sys.executable, '-X', 'utf8', '-u', str(script), '--scope', str(scope), *flags]
    subprocess.run(cmd, check=True)


def run(scope, demand, alternative, decision_only=False, frozen_manual=None, model16_reference=None):
    read_scope(scope)
    completed, pending = {}, []
    price_report = scope / 'price_semantic_report.json'
    existing = list((scope / 'price_holdout').glob('*/report.json')) if not decision_only else []
    if len(existing) > 1:
        raise ValueError('Multiple price reports: choose an explicit comparison instead of guessing')
    if existing:
        run_report = read(existing[0])
        if (run_report['contract']['scope'] != file_hash(scope / 'scope.json')
                or run_report['contract']['cache'] != file_hash(scope / 'price_semantic_features.json')):
            raise ValueError('Saved price report belongs to different inputs')
        if not check_output(existing[0], existing[0].with_name('predictions.joblib'), 'prediction_sha256'):
            raise ValueError('Saved price inference has no prediction receipt')
        completed['price'] = str(existing[0])
    elif not decision_only and check_output(price_report, scope / 'price_semantic_features.json', 'sha256'):
        flags = ['--frozen-manual', str(frozen_manual)] if frozen_manual else []
        run_step(MODEL18 / 'heldout_price_evaluation.py', scope, flags)
        path, = (scope / 'price_holdout').glob('*/report.json')
        completed['price'] = str(path)
    elif not decision_only:
        pending.append('price_semantics')

    if not check_output(scope / 'decision_semantic_report.json',
                        scope / 'decision_semantic_features.csv', 'sha256'):
        return {'completed': completed, 'pending': [*pending, 'decision_semantics']}

    script = HERE / 'evaluate_frozen_holdout.py'
    price = scope / 'holdout_fair_price.json'
    if not check_output(price, scope / 'holdout_fair_price.joblib', 'output_sha256'):
        flags = ['--model16-reference', str(model16_reference)] if model16_reference else []
        run_step(script, scope, ['--kind', 'bridge', *flags])
    required = {}
    for kind, model in [('demand', demand), ('alternative', alternative)]:
        result = scope / f'{kind}_holdout_report.json'
        if not check_output(result, scope / f'{kind}_holdout_predictions.joblib', 'predictions_sha256'):
            run_step(script, scope, ['--kind', kind, '--model-folder', str(model)])
        record = read(result)
        if record['training_model_sha256'] != file_hash(model / 'models.joblib'):
            raise ValueError(f'Saved holdout {kind} used different model weights')
        required[kind] = record['predictions_sha256']
        completed[kind] = str(result)
    result = scope / 'buy_holdout_report.json'
    if not check_output(result, scope / 'buy_holdout_actions.joblib', 'action_sha256'):
        run_step(script, scope, ['--kind', 'buy'])
    if read(result)['predictions'] != required:
        raise ValueError('Saved buy timing report used different upstream predictions')
    proof = scope / 'holdout_verification.json'
    if not proof.exists():
        run_step(HERE / 'verify_holdout_outputs.py', scope, [])
    audit = read(proof)
    files = {f'{kind}_holdout_report.json' for kind in ('demand', 'alternative', 'buy')} | {
        'demand_holdout_predictions.joblib', 'alternative_holdout_predictions.joblib', 'buy_holdout_actions.joblib'}
    if (audit['status'] != 'verified_diagnostic' or set(audit['input_hashes']) != files
            or any(file_hash(scope / name) != sha for name, sha in audit['input_hashes'].items())):
        raise ValueError('Saved verification belongs to different holdout artifacts')
    return {'completed': {**completed, 'buy': str(result), 'verification': str(proof)}, 'pending': pending}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scope', 'demand', 'alternative'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--decision-only', action='store_true',
                        help='Additional decision holdout; leave the primary price evaluation untouched')
    parser.add_argument('--frozen-manual', type=Path)
    parser.add_argument('--model16-reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.scope.resolve(), args.demand.resolve(), args.alternative.resolve(),
                         args.decision_only, args.frozen_manual, args.model16_reference),
                     ensure_ascii=False, indent=2))
