"""Fit/check a Model19 alternative candidate on explicitly assigned development archives."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from alternative_candidate import KEYS, attach_labels, fit, predict, source_features
from alternative_endpoints import from_verified_inputs
from endpoint_labels import WINDOWS, canonical_frame, coverage_records, identity_map, load_raw, local, proof
from registration import HERE, PROTOCOL, read, sha

ROLES = ('fit', 'calibration', 'development_check')


@dataclass
class DevelopmentPair:
    start: pd.Timestamp
    end: pd.Timestamp
    codes: dict
    panel: pd.DataFrame
    identity_rows: pd.DataFrame
    audit: dict


def verify_clock(frame):
    clock = frame.last_observed_at.max()
    if pd.isna(clock):
        raise ValueError('No verified endpoint clock')
    return clock


def identity_records(frame):
    fields = KEYS + ['created_at_unix', 'observation_state', 'canonical_ticket_id']
    return frame.reindex(columns=fields, fill_value='').drop_duplicates()


def load_pair(source, target, slot):
    source_proof = proof(source)
    target_proof = proof(target)
    left, right = (load_raw(x) for x in (source, target))
    start, end = verify_clock(left), verify_clock(right)
    if end <= start:
        raise ValueError('Development result must follow source')
    # Build all predictions' inputs before interpreting the target.
    features = source_features(canonical_frame(left), start)
    labels, audit = from_verified_inputs(left, right, coverage_records([target]), target,
                                         read(target_proof[0]), start, end, slot,
                                         allow_partial_diagnostic=True)
    panel = attach_labels(features, labels)
    bound = {}
    for name, (path, digest, commit) in zip(('source', 'target'), (source_proof, target_proof)):
        if sha(path) != digest:
            raise ValueError('Archive evidence changed while constructing the development role')
        bound[name] = dict(commit=commit, evidence_sha256=digest, folder=str(path.parent))
    return DevelopmentPair(start, end, bound, panel,
                           pd.concat([identity_records(left), identity_records(right)]), audit)


def temporal_issues(pairs):
    issues = [f'{role}: less than seven days of follow-up' for role, pair in pairs.items()
              if pair.end < pair.start + pd.Timedelta(days=max(WINDOWS))]
    for first, second in zip(ROLES, ROLES[1:]):
        if pairs[first].end > pairs[second].start:
            issues.append(f'{first} outcomes extend past {second} origin')
    return issues


def write_json(path, document):
    with path.open('x', encoding='utf-8') as out:
        json.dump(document, out, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        out.write('\n')


def development_scope(pairs, combined):
    """Include all inspected development roles, even rows not used for tree/weight updates."""
    panel=pd.concat([p.panel for p in pairs.values()],ignore_index=True)
    physical=set(panel.physical)
    exact=set(panel.event_id.astype(str)+'|ticket:'+panel.ticket_id.astype(str))
    return {'id_keys':sorted(exact|physical|{k for k,v in combined.items() if v in physical}),
            'text_sha256_nfkc':sorted(set(panel.text_hash)-{''})}


def save_comparison_evidence(stage, bundle, result, scope):
    weight=stage/'alternative_candidate.joblib'
    joblib.dump(bundle,weight,compress=3)
    prior=stage/'alternative_training_prior.json'
    write_json(prior,{'schema':'same_performance_training_prevalence_v1','horizons':list(WINDOWS),
                      'probabilities':[bundle['fit_prior'][h] for h in WINDOWS],
                      'basis':'confirmed_training_only_laplace_then_cumulative_projection',
                      'protocol_sha256':result['protocol_sha256'],
                      'development_through_jst':result['development_through_jst']})
    index=stage/'alternative_development_identities.joblib'
    joblib.dump(scope,index,compress=3)
    members={'candidate':weight,'matching_candidate_without_price':weight,'fixed_training_prior':prior}
    result['development_overlap']={}
    for member,path in members.items():
        proof=stage/(member+'_scope.json')
        write_json(proof,{'status':'development_scope_reproduced','task':'alternative','member':member,
                          'protocol_sha256':result['protocol_sha256'],'index_sha256':sha(index),
                          'model_sha256':sha(path),'development_data_through_jst':result['development_through_jst'],
                          'scope_basis':'all three inspected same-performance development roles and verified alias links'})
        result['development_overlap'][member]=dict(registry=index.name,receipt=proof.name,weight=path.name)
    result['weight_sha256']=sha(weight)
    result['prior_sha256']=sha(prior)


def train(role_paths, output):
    if output.exists():
        raise ValueError('Choose a new Model19 output directory')
    pairs = {}
    for role, paths in zip(ROLES, role_paths):
        print(f'Alternative {role}: {paths[0].name} -> {paths[1].name}', flush=True)
        pairs[role] = load_pair(*paths, len(pairs)+1)
    combined = identity_map([x.identity_rows for x in pairs.values()])
    for i in pairs.values():
        keys = i.panel.event_id.astype(str) + '|ticket:' + i.panel.ticket_id.astype(str)
        i.panel['physical'] = keys.map(combined)
        if i.panel.physical.isna().any():
            raise ValueError('Missing physical identity in the archived inventory')
        # If later identity evidence makes a source-side pair ambiguous, use it
        # only for purging, never for regenerating the input features.
        ambiguous = i.panel.duplicated(['physical','horizon_days'], keep=False)
        i.panel.loc[ambiguous, 'abstain_reason'] = 'ambiguous_identity'
    issues = temporal_issues(pairs)
    bundle, result = fit(*(pairs[role].panel for role in ROLES), temporal_issues=issues)
    code = {name: sha(HERE/name) for name in (
        'alternative_candidate.py', 'alternative_endpoints.py', 'endpoint_labels.py',
        'demand_inventory_evidence.py',
        'fit_alternative_candidate.py')}
    result.update(
        protocol_sha256=sha(PROTOCOL), code_sha256=code,
        final_candidate_frozen=False, candidate_weight_created=bundle is not None,
        development_through_jst=local(pairs['development_check'].end).isoformat(),
        roles={name: dict(origin_jst=local(p.start).isoformat(), result_jst=local(p.end).isoformat(),
                          source_listing_count=int(p.panel.horizon_days.eq(1).sum()), evidence=p.codes,
                          confirmed_label_counts={str(h): {str(c): int(p.panel.loc[
                              p.panel.horizon_days.eq(h), 'outcome'].eq(c).sum())
                              for c in (-1,0,1)} for h in WINDOWS},
                          evidence_audit=p.audit) for name,p in pairs.items()})
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m19_alt_fit_',dir=output.parent) as temp:
        stage=Path(temp)/'staged'
        stage.mkdir()
        if bundle is not None:
            bundle.update(code_sha256=code, protocol_sha256=result['protocol_sha256'],
                          development_through_jst=result['development_through_jst'])
            save_comparison_evidence(stage,bundle,result,development_scope(pairs,combined))
        write_json(stage/'report.json', result)
        stage.rename(output)
    return result


def score_source(source, development, output):
    result = read(development/'report.json')
    weight = development/'alternative_candidate.joblib'
    if not result.get('training_performed') or result.get('weight_sha256') != sha(weight):
        raise ValueError('No verified alternative candidate weights')
    if result['protocol_sha256'] != sha(PROTOCOL) or any(
            sha(HERE/name) != digest for name,digest in result['code_sha256'].items()):
        raise ValueError('Fit protocol or code changed since development')
    bundle = joblib.load(weight)
    verified, digest, _ = proof(source)
    raw = load_raw(source)
    origin = verify_clock(raw)
    if local(origin) <= pd.Timestamp(result['development_through_jst']):
        raise ValueError('Origin must be strictly after the development evaluation period')
    features = source_features(canonical_frame(raw), origin)
    preds = predict(bundle, features)
    if sha(verified) != digest:
        raise ValueError('Source evidence changed while scoring')
    # This output deliberately does not claim prospective identity clearance.
    preds['development_diagnostic_only'] = True
    with output.open('x', encoding='utf-8', newline='') as out:
        preds.to_csv(out, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    learning = sub.add_parser('train')
    for role in ROLES:
        learning.add_argument('--'+role.replace('_','-'), type=Path, nargs=2, required=True,
                              metavar=('SOURCE','RESULT'))
    learning.add_argument('--output', type=Path, required=True)
    scoring = sub.add_parser('score-source')
    for field in ('source', 'development', 'output'):
        scoring.add_argument('--'+field, type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'train':
        report = train([tuple(p.resolve() for p in getattr(args, role)) for role in ROLES],
                       args.output.resolve())
        print(json.dumps({k: report[k] for k in ('status','training_performed','temporal_issues')},
                         ensure_ascii=False), flush=True)
    else:
        score_source(args.source.resolve(), args.development.resolve(), args.output.resolve())
