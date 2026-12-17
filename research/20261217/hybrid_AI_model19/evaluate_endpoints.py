"""Score sealed price, demand and alternative forecasts using independent snapshots."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from adoption_gate import buy_gate, price_gate, probability_gate
from alternative_endpoints import buy_labels
from buy_policy import profile_values, verify_actions
from endpoint_labels import build
from evidence_chain import verify_all
from evaluation_overlap import mask_for_score, registries
from operating_receipts import grade as grade_operations, phase_samples
from paired_outcomes import attach_outcomes
from registration import read, sha

TASKS = ('reference_price','conditional_sale_price','demand','alternative')


def forecast_file(receipt, task):
    manifest = read(Path(receipt['forecast_manifest']))
    name = task+'.joblib'
    expected = manifest['forecast_sha256'][name]
    path = Path(receipt['forecast_manifest']).parent/name
    if (receipt['forecast_files'].get(str(path.resolve())) != expected or sha(path) != expected):
        raise ValueError('Required forecast is not part of the sealed manifest')
    return path


def score(freeze, receipts, targets):
    pinned=sha(freeze)
    receipt_hashes=[sha(p) for p in receipts]
    verify_all(freeze, receipts)
    manifest = read(freeze)
    contract_path = Path(manifest['roles']['feature_contract']).resolve()
    if manifest['files'].get(str(contract_path)) != sha(contract_path):
        raise ValueError('Model feature usage is not frozen')
    contract=read(contract_path)
    development_scopes=registries(manifest['roles'],manifest['files'],manifest['protocol'],
                                   manifest['development_cutoff_jst'])
    uses_price = {task:contract[f'{task}_uses_upstream_price'] for task in ('demand','alternative')}
    if any(type(value) is not bool for value in uses_price.values()):
        raise ValueError('Explicit demand and alternative price feature declarations required')
    if len(targets) != len(receipts):
        raise ValueError('Supply exactly one verified outcome endpoint per sealed window')
    buys='buy_policy' in manifest['roles']
    if buys:
        profile=contract['buy_proxy_profile']
        profile_values(profile)
    by_task = {name:[] for name in (*TASKS, *(['buy_policy'] if buys else []))}
    input_audit = []
    operation_samples=[]
    for number, (path, target) in enumerate(zip(receipts, targets), 1):
        receipt = read(path)
        source_evidence = Path(receipt['evidence'])
        if source_evidence.name != 'snapshot_evidence.json':
            raise ValueError('A sealed snapshot manifest is required')
        forecasts={task:joblib.load(forecast_file(receipt,task)) for task in by_task}
        operation_samples.append(phase_samples(read(Path(receipt['forecast_manifest'])),forecasts,
                                               uses_semantics=contract.get('uses_semantics')))
        if buys:
            verify_actions(forecasts['buy_policy'],*(forecasts[task] for task in TASKS),profile)
        price,demand,alternative,audit,exclusions=build(source_evidence.parent,target,number,
            include_alternative=True,development_scopes=development_scopes)
        actual = pd.Timestamp(audit['observed_origin_jst'])
        if (actual != pd.Timestamp(receipt['observed_origin_jst'])
                or audit['evidence'][str(source_evidence)] != receipt['evidence_sha256']):
            raise ValueError('Outcome reconstruction does not use the sealed source endpoint')
        actuals={'demand':demand,'alternative':alternative}
        if buys:
            actuals['buy_policy']=buy_labels(demand,alternative)
        for task in by_task:
            data = forecasts[task]
            labels=actuals.get(task,price)
            labelled = attach_outcomes(task, data, labels, actual)
            labelled,exclusion_report=mask_for_score(labelled,exclusions,task)
            audit['development_overlap'][task].update(exclusion_report)
            by_task[task].append(labelled)
        input_audit.append({**audit,'sealed_origin_receipt_sha256':receipt_hashes[number-1]})
    verify_all(freeze, receipts)
    if sha(freeze)!=pinned or [sha(p) for p in receipts]!=receipt_hashes:
        raise ValueError('Freeze or sealed origin was changed during evaluation')
    if any(sha(Path(path)) != digest for audit in input_audit
           for path,digest in audit['evidence'].items()):
        raise ValueError('Outcome endpoint evidence has been changed')
    result = {task:price_gate(pd.concat(by_task[task],ignore_index=True),task)
              for task in TASKS if task not in uses_price}
    for task in uses_price:
        result[task]=probability_gate(pd.concat(by_task[task],ignore_index=True),task,uses_price=uses_price[task])
    if buys:
        result['buy_policy']=buy_gate(pd.concat(by_task['buy_policy'],ignore_index=True),profile)
    result['operations']=grade_operations(operation_samples)
    return {'status':'independent_endpoint_scores_partial_suite',
            'results':result,'origins':input_audit,
            'not_run':(['operating_checks'] if any(v is None for v in operation_samples) else [])+
                      ([] if buys else ['buy_policy_not_enabled']),
            'production_promotion':False,
            'candidate_adoption_verified':False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',required=True,type=Path)
    p.add_argument('--receipt',required=True,action='append',type=Path)
    p.add_argument('--target',required=True,action='append',type=Path)
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    freeze = a.freeze.resolve()
    scores = score(freeze, [v.resolve() for v in a.receipt], [v.resolve() for v in a.target])
    with a.output.open('x',encoding='utf-8') as stream:
        json.dump(scores,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(a.output)
