"""Freeze and prepare a disjoint seven-day comparison without fitting new weights."""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from fit_first_common import HORIZONS
from holdout_endpoint_audit import run as endpoint_audit
from holdout_semantic_scope import HERE, ROOT, MODEL18, plan, read_scope
from observation import snapshot_end
from progress import atomic_json
from run_ready_holdout import run as run_ready
from snapshot_inputs import load_raw
from stage_cache import file_hash, fingerprint

ARTIFACTS = HERE / 'artifacts'
OUTPUT = ARTIFACTS / 'frozen_candidate_round'
REF = MODEL18 / 'artifacts_v2/references/a50c5b7786d3ceca08d7'
MODEL18_BASE = MODEL18 / 'artifacts_v2/backtest/9d565d7a2be7f4ff83d5'
MODEL18_REFINED = MODEL18 / 'artifacts_v2/price_refinement/f58efac778c7a5877477'
MANUAL = ARTIFACTS / 'fit_first_inputs_20261112_121401_493224/frozen_context'
MODELS = {'demand': ARTIFACTS / 'future_holdout_decision_models/62f317266bf18c873208',
          'alternative': ARTIFACTS / 'future_holdout_decision_models/fe5b08324a810f2d0bf0'}
BUY_MODELS = {
    'first_offer': ARTIFACTS / 'first_offer_policy/8b777505cf3e18e6ee3f/first_trained.joblib',
    'market_residual': ARTIFACTS / 'market_anchored_offer_policy/b0cf9a461f3004272a0a/candidate.joblib',
    'direct_buy': ARTIFACTS / 'direct_buy_advantage/6b15254cb4220b0dc6e3/candidate.joblib',
}
USED = [ARTIFACTS / 'future_holdout_semantics' / key / 'holdout_verification.json'
        for key in ('893f055ad1aad51b3423', '9385b7f4a2813c2d7aa6')]
DAYS = max(HORIZONS)
GATES = {
    'price': {'minimum_sold': 100, 'minimum_events': 5,
              'scope': 'shared QC rows, exclude training IDs/aliases/text, exactly seven days',
              'criteria': 'refined MAE lower than Model16 and unchanged initial listing price; disclose MAPE and low-price support'},
    'demand': {'minimum_sold': 25, 'minimum_events': 5,
               'scope': 'each horizon, matched confirmed labels and unseen ticket/description cohort',
               'criteria': 'lower multiclass log loss and no decrease in sold AP; report top-decile capture separately'},
    'alternative': {'minimum_no_offer': 50, 'minimum_no_offer_events': 3,
                    'scope': 'each horizon, observed outcomes; missing inventory is never negative',
                    'criteria': 'lower log loss and Brier than independently fit horizon models'},
    'buy': {'minimum_joint_known': 200, 'minimum_events': 5,
            'scope': 'each horizon, same known pairs, first observed compatible price, no actual purchases assumed',
            'criteria': 'lower proxy loss than always wait at both 0.50 and 0.75 success assumptions; report counts and scenario sensitivity'},
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_hashes(guards):
    for path, expected in guards.items():
        if file_hash(path) != expected:
            raise ValueError(f'Pinned input changed: {path}')


def create_contract():
    prior = []
    paths = [*USED, Path(__file__)]
    for path in USED:
        proof = read(path)
        if proof['status'] != 'verified_diagnostic':
            raise ValueError('Previously inspected outcome ranges lack verification')
        prior.append([proof['origin_jst'], proof['target_jst']])
    price_files = {'16': REF / 'model16.joblib', '18': MODEL18_BASE / 'model18.joblib',
                   '18_refined': MODEL18_REFINED / 'price_candidate.joblib'}
    price_spec = read(MODEL18_BASE / 'spec.json')['input_manifest']
    for kind in ('artist', 'tour', 'venue'):
        table, = MANUAL.glob(f'*_master_{kind}.csv')
        if file_hash(table) != price_spec[f'手動_data/master_{kind}.csv']:
            raise ValueError('Frozen manual table differs from price training input')
        paths.append(table)
    paths += list(price_files.values()) + [MODEL18_BASE / name for name in ('spec.json', 'features.joblib')]
    paths += [MODEL18_REFINED / 'report.json', *sorted(REF.glob('*.*'))]
    paths += [HERE / name for name in ('holdout_semantic_scope.py', 'holdout_endpoint_audit.py',
              'snapshot_inputs.py', 'observation.py', 'evaluate_frozen_holdout.py',
              'run_ready_holdout.py', 'verify_holdout_outputs.py', 'replay_first_offer.py',
              'market_anchored_offer_policy.py', 'direct_buy_advantage.py', 'buy_joint_cost_candidate.py')]
    paths += [MODEL18 / name for name in ('heldout_price_evaluation.py', 'dataset.py', 'legacy_loader.py')]
    components = {'price': {k: file_hash(p) for k, p in price_files.items()}}
    for name, folder in MODELS.items():
        report, weights = folder / 'report.json', folder / 'models.joblib'
        meta = read(report)
        if (meta['status'] != 'frozen_unscored' or meta['contract']['kind'] != name
                or file_hash(weights) != meta['model_sha256']):
            raise ValueError(f'Cannot freeze the exact {name} baseline/candidate')
        paths += [report, weights]
        components[name] = {'baseline': 'multiclass' if name == 'demand' else 'independent',
                            'candidate': meta['contract']['candidate'], 'sha256': meta['model_sha256']}
    components['buy'] = {}
    for name, weights in BUY_MODELS.items():
        report = weights.with_name('fit.json')
        receipt = read(report)
        sha = receipt['hashes']['first_trained'] if name == 'first_offer' else receipt['candidate_sha256']
        if sha != file_hash(weights):
            raise ValueError('Buy policy weights differ from their training receipt')
        paths.extend((report, weights))
        components['buy'][name] = sha
    return {'schema': 'disjoint_candidate_round_v1', 'status': 'frozen_unscored',
            'previous_outcome_windows_jst': prior, 'origin_strictly_after_jst': str(
                max(pd.Timestamp(end) for _, end in prior)), 'horizons': list(HORIZONS),
            'components': components, 'gates': GATES,
            'file_sha256': {str(p): file_hash(p) for p in set(paths)},
            'sampling_period': 'New complete snapshots, no tuning or automatic promotion. Thresholds are minimum reporting support, not statistical power.'}


def freeze():
    contract = create_contract()
    path = OUTPUT / fingerprint('disjoint_candidate_round', contract)[:20] / 'contract.json'
    if path.exists() and read(path) != contract:
        raise ValueError('Existing candidate contract changed')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=False)
        atomic_json(path, contract)
    return path


def open_contract(path):
    contract = read(path)
    key = fingerprint('disjoint_candidate_round', contract)[:20]
    if (path != OUTPUT / key / 'contract.json' or contract['status'] != 'frozen_unscored'
            or contract['horizons'] != list(HORIZONS)):
        raise ValueError('Need an immutable published candidate-round contract')
    check_hashes(contract['file_sha256'])
    return contract


def local_inventory(contract):
    cutoff = pd.Timestamp(contract['origin_strictly_after_jst'])
    captured = []
    for folder in sorted((ARTIFACTS / 'future_holdout_inputs').glob('*202611*')):
        proof = folder / 'snapshot_evidence.json'
        if not proof.is_file():
            continue
        stamp = snapshot_end(load_raw(folder))
        if pd.notna(stamp):
            captured.append({'folder': str(folder), 'stamp': str(stamp), 'can_be_fresh_origin': bool(stamp > cutoff)})
    lacks_proof = sorted(p.name for p in (ROOT / 'tiketen_date_data').glob('data_11_*')
                         if not (p / 'snapshot_evidence.json').is_file())
    new_pair_possible = any(pd.Timestamp(b['stamp']) >= pd.Timestamp(a['stamp'])+pd.Timedelta(days=DAYS)
                            for a in captured if a['can_be_fresh_origin'] for b in captured)
    return {'captured': captured, 'local_november_folders_without_same_version_evidence': lacks_proof,
            'new_pair_possible_by_time_only': new_pair_possible}


def check_dates(contract, start, end, proof):
    if (pd.isna(start) or pd.isna(end) or start.tzinfo is not None or end.tzinfo is not None
            or start <= pd.Timestamp(contract['origin_strictly_after_jst'])):
        raise ValueError('This origin is not strictly after all inspected outcomes (JST)')
    stop = start + pd.Timedelta(days=DAYS)
    if end < stop:
        raise ValueError(f'Seven full days are required; closes at {stop} JST')
    first, last = [x.tz_localize('Asia/Tokyo').tz_convert('UTC').date() for x in (start, stop)]
    evidence = proof.get('arrival_scope')
    obs = proof['observation_files_utc_days']
    if (not isinstance(evidence, dict) or not proof['evidence_hashes'].get('arrival_evidence.jsonl')
            or date.fromisoformat(evidence['from_utc_date']) > first
            or date.fromisoformat(evidence['through_utc_date']) < last
            or date.fromisoformat(obs[0]) > first or date.fromisoformat(obs[1]) < last):
        raise ValueError('First-sighting and observation evidence must cover the whole seven days in UTC')
    return str(stop)


def inspect_pair(contract, source, target):
    paths = [source / 'snapshot_evidence.json', target / 'snapshot_evidence.json']
    stamps = [snapshot_end(load_raw(p)) for p in (source, target)]
    close = check_dates(contract, *stamps, read(paths[1]))
    return {'start_jst': str(stamps[0]), 'end_jst': str(stamps[1]), 'seven_days_matured_jst': close,
            'audit': str(endpoint_audit(source, target))}


def qualification(adequate, preferred):
    return 'insufficient_support' if not adequate else ('candidate_won' if preferred else 'retain_baseline')


def price_comparison(report, gates):
    scores = report['metrics']
    baseline = ('model16', 'asking_price_at_origin')
    adequate = report['rows'] >= gates['minimum_sold'] and report['events'] >= gates['minimum_events']
    better = all(scores['model18_refined']['all']['mae_yen'] < scores[key]['all']['mae_yen'] for key in baseline)
    return {'status': qualification(adequate, better), 'rows': report['rows'], 'events': report['events'],
            'metrics': scores}


def decision_comparison(frame, kind, choice, gates):
    target = 'true_state' if kind == 'demand' else 'true_alternative'
    report = {}
    for h in HORIZONS:
        horizon = frame.loc[frame.horizon_days.eq(h)]
        if kind == 'demand':
            horizon = horizon.loc[~(horizon.seen_training_ticket | horizon.seen_training_description)]
        summary = {}
        for recipe in (choice['baseline'], choice['candidate']):
            rows = horizon.loc[horizon.recipe.eq(recipe)]
            known = rows.loc[rows[target].ge(0)]
            events = known.event_id.nunique()
            if kind == 'demand':
                favorable = known.true_state.eq(1)
                probability = known[['p_active', 'p_sold', 'p_deleted']]
                top = rows.sort_values(['p_sold', 'ticket_id'], ascending=[False, True]).head((len(rows)+9)//10)
                summary[recipe] = {'rows': len(known), 'events': events, 'sold': int(favorable.sum()),
                    'log_loss': float(log_loss(known[target], probability, labels=[0, 1, 2])) if len(known) else None,
                    'sold_ap': float(average_precision_score(favorable, known.p_sold)) if favorable.nunique()==2 else None,
                    'top_10_percent_sold': int(top.true_state.eq(1).sum()),
                    'top_10_percent_unknown': int(top.true_state.lt(0).sum())}
            else:
                absent = known.true_alternative.eq(0)
                summary[recipe] = {'rows': len(known), 'events': events, 'no_offer': int(absent.sum()),
                    'no_offer_events': known.loc[absent, 'event_id'].nunique(),
                    'log_loss': float(log_loss(known[target], known.p_alternative, labels=[0, 1])) if len(known) else None,
                    'brier': float(brier_score_loss(known[target], known.p_alternative)) if len(known) else None}
        base, cand = (summary[choice[k]] for k in ('baseline', 'candidate'))
        if kind == 'demand':
            adequate = (base['sold'] >= gates['minimum_sold'] and base['events'] >= gates['minimum_events']
                        and all(s['sold_ap'] is not None for s in (base, cand)))
            won = adequate and cand['log_loss'] < base['log_loss'] and cand['sold_ap'] >= base['sold_ap']
        else:
            adequate = (base['no_offer'] >= gates['minimum_no_offer']
                        and base['no_offer_events'] >= gates['minimum_no_offer_events']
                        and base['rows'] > base['no_offer'])
            won = adequate and cand['log_loss'] < base['log_loss'] and cand['brier'] < base['brier']
        report[str(h)] = {'status': qualification(adequate, won), 'metrics': summary}
    return report


def frozen_policy_results(scope, gates):
    from buy_joint_cost_candidate import base_pair
    from direct_buy_advantage import evaluate
    from market_anchored_offer_policy import score
    from replay_first_offer import run as chronological
    from train_first_offer_policy import supervised_target

    chron = chronological(scope)
    outcomes = joblib.load(chron.with_name('outcomes.joblib'))
    d = joblib.load(scope / 'demand_holdout_predictions.joblib')
    a = joblib.load(scope / 'alternative_holdout_predictions.joblib')
    paired = base_pair(d, a, d.loc[d.recipe.eq('multiclass') & d.horizon_days.eq(min(HORIZONS))]).reset_index(drop=True)
    from buy_aligned_candidate import KEYS
    columns = KEYS + ['true_state']
    known_demand = paired[columns].merge(outcomes[columns], on=KEYS, validate='one_to_one',
                                        how='left', suffixes=('', '_observed'))
    if not known_demand.true_state.eq(known_demand.true_state_observed).all():
        raise ValueError('First-offer policy replay disagrees with frozen demand outcomes')
    first = supervised_target(paired, outcomes)
    published = {key: joblib.load(path) for key, path in BUY_MODELS.items()}
    continuous, values, actions = score(paired, first, published['first_offer'], published['market_residual'])
    direct, direct_actions = evaluate(first, published['direct_buy'])
    candidates = {}
    for h, rows in first.groupby('horizon_days'):
        known = rows.loc[rows.true_state.ge(0) & rows.true_alternative.ge(0)]
        item = candidates[str(h)] = {'known_pairs': len(known), 'events': known.event_id.nunique(),
                                     'outside_observable_label': len(rows) - len(known), 'profiles': {}}
        adequate = len(known) >= gates['minimum_joint_known'] and item['events'] >= gates['minimum_events']
        for profile, choices in continuous[str(h)]['profiles'].items():
            values_by_policy = {**choices, 'direct_buy': direct[str(h)][profile]['selected']['loss']}
            results = item['profiles'][profile] = {}
            for name, series in values_by_policy.items():
                won = all(series[rate]['mean_regret_yen'] < choices['always_wait'][rate]['mean_regret_yen']
                          for rate in ('0.5', '0.75'))
                results[name] = {'loss': series, 'status': qualification(adequate, won)}
    return {'summary': candidates, 'chronological_receipt': str(chron),
            'outputs': {'policies': actions, 'direct_policy': direct_actions, 'savings_estimates': values}}


def start(scope, contract):
    _, spec = read_scope(scope)
    source, target = Path(spec['source']), Path(spec['target'])
    if (spec['contract']['alternative_label_days'] != DAYS
            or spec['contract'].get('price_label_days') != DAYS):
        raise ValueError('Use the full seven-day paired prepared scope')
    check_dates(contract, pd.Timestamp(spec['start_jst']), pd.Timestamp(spec['end_jst']),
                read(target / 'snapshot_evidence.json'))
    check_hashes(spec['contract']['manifests'])
    result = run_ready(scope, MODELS['demand'], MODELS['alternative'],
                       frozen_manual=MANUAL, model16_reference=REF)
    if 'price' in result['completed']:
        record = read(Path(result['completed']['price']))
        if record['contract']['models'] != contract['components']['price']:
            raise ValueError('Price comparisons used different weights from the candidate contract')
    check_hashes(contract['file_sha256'])
    if result['pending']:
        return {**result, 'scope': str(scope), 'stage': 'awaiting_scoped_semantics'}
    from fit_first_worker import atomic_joblib
    gates = contract['gates']
    proof = read(Path(result['completed']['verification']))
    guards = {str(scope / name): value for name, value in proof['input_hashes'].items()}
    policies = frozen_policy_results(scope, gates['buy'])
    comparisons = {'price': price_comparison(record, gates['price']), 'buy': policies['summary']}
    for k in ('demand', 'alternative'):
        comparisons[k] = decision_comparison(joblib.load(scope / f'{k}_holdout_predictions.joblib'),
                                             k, contract['components'][k], gates[k])
    check_hashes(guards)
    check_hashes(contract['file_sha256'])
    destination = scope / 'frozen_round' / fingerprint('comparison', contract)[:20]
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for kind, frame in policies['outputs'].items():
        path = destination / (kind+'.joblib')
        atomic_joblib(frame, path)
        files[kind] = file_hash(path)
    report = destination / 'report.json'
    atomic_json(report, {'status': 'compared_not_promoted', 'jst': [spec['start_jst'], spec['end_jst']],
                'first_offer_evidence': policies['chronological_receipt'], 'comparison': comparisons,
                'policy_output_sha256': files, 'actual_purchases_observed': False})
    return {**result, 'stage': 'compared_not_promoted', 'scope': str(scope), 'report': str(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('freeze')
    for name in ('local-check', 'audit', 'prepare', 'score'):
        action = sub.add_parser(name)
        action.add_argument('--contract', required=True, type=Path)
        if name in ('audit', 'prepare'):
            action.add_argument('--source', required=True, type=Path)
            action.add_argument('--target', required=True, type=Path)
        if name == 'score':
            action.add_argument('--scope', required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'freeze':
        print(freeze())
        return
    contract = open_contract(args.contract.resolve())
    if args.action == 'local-check':
        result = local_inventory(contract)
    elif args.action == 'score':
        result = start(args.scope.resolve(), contract)
    else:
        source, target = args.source.resolve(), args.target.resolve()
        result = inspect_pair(contract, source, target)
        if args.action == 'prepare':
            result['scope'] = str(plan(source, target, DAYS, price_days=DAYS))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
