"""Immutable local receipts for candidate freeze and source-only predictions.

The receipts bind bytes and enforce the local workflow clock. They are not
third-party timestamp attestations and do not replace snapshot evidence.
"""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

import pandas as pd

from registration import JST, PROTOCOL, read, read_registration, sha, timestamp, validate_schedules

ROLES = {'reference_price','conditional_sale_price','demand','alternative','inference_code',
         'manual_or_no_manual_declaration','development_report','feature_contract','inference_environment'}
HORIZON = timedelta(days=7)
SLOT = timedelta(hours=2)
FORECASTS = {'reference_price.joblib','conditional_sale_price.joblib','demand.joblib','alternative.joblib'}


def store(path, value):
    payload = json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as output:
        output.write(payload)


def verify_files(manifest):
    if not manifest:
        raise ValueError('Empty pinned input set')
    for path, expected in manifest.items():
        if sha(Path(path)) != expected:
            raise ValueError(f'Expected frozen bytes at {path}')


def schedule(anchor, origins, protocol):
    validate_schedules(anchor.isoformat(),origins,protocol)
    at = [timestamp(v) for v in origins]
    if len(at) != protocol['final_design']['minimum_nonoverlapping_origins']:
        raise ValueError('Pin exactly the prespecified number of windows; no optional favorable stopping')
    if any(b-a < HORIZON+SLOT for a,b in zip(at,at[1:])):
        raise ValueError('Reserve the source acquisition allowance between full windows')
    return [v.astimezone(JST).isoformat() for v in at]


def freeze(component_manifest, plan, output):
    baseline=read_registration()
    protocol=read(PROTOCOL)
    components=read(component_manifest)
    roles=components['roles']
    if set(roles) not in (ROLES, ROLES|{'buy_policy'}):
        raise ValueError('A complete phase-ready candidate is required')
    if components['status']!='ready_to_freeze_prospective' or components.get('has_unverified_manual_inputs') is not False:
        raise ValueError('Unresolved model or manual-metadata provenance')
    if components.get('production_promotion') is not False:
        raise ValueError('Freezing candidates must not change practice')
    files={str(Path(p).resolve()):digest for p,digest in components['files'].items()}
    intended={str(Path(v).resolve()) for v in roles.values()}
    if not intended.issubset(files):
        raise ValueError('All model roles must be pinned')
    verify_files(files)
    now=datetime.now(JST)
    cut=timestamp(components['training_labels_known_through'])
    if cut>=now:
        raise ValueError('Learned candidate requires completed observations')
    # A learned comparator may have seen rows the candidate has never seen.
    # Reject incomplete scope evidence before acquiring any prospective data.
    from evaluation_overlap import registries
    registries(roles,files,baseline['inputs']['protocol_sha256'],cut)
    cadence=schedule(now,read(plan)['origins'],protocol)
    store(output,{'type':'frozen_candidate_schedule_v1','candidate_manifest_sha256':sha(component_manifest),
                  'registered_at':now.isoformat(),'plan_sha256':sha(plan),
                  'development_cutoff_jst':cut.astimezone(JST).isoformat(),
                  'protocol':baseline['inputs']['protocol_sha256'],'roles':roles,
                  'files':files,'origins':cadence,'production_promotion':False})


def open_freeze(path):
    chain=read(path)
    if (chain['type']!='frozen_candidate_schedule_v1' or chain['production_promotion'] is not False
            or chain['protocol']!=read_registration()['inputs']['protocol_sha256']):
        raise ValueError('Candidate freeze does not match the preregistered evaluation')
    schedule(timestamp(chain['registered_at']),chain['origins'],read(PROTOCOL))
    if timestamp(chain['development_cutoff_jst'])>=timestamp(chain['registered_at']):
        raise ValueError('Development observations overrun the candidate freeze')
    verify_files(chain['files'])
    return chain


def allowed_capture(planned, origin, now, frozen_at):
    if not frozen_at < planned <= origin < planned+SLOT:
        raise ValueError('Observation is outside the prespecified source window')
    if not origin <= now <= min(origin+SLOT,planned+SLOT):
        raise ValueError('Forecast was not secured before any forecast outcome window')


def seal(freeze_path, slot, source, prediction, output):
    chain=open_freeze(freeze_path)
    if not 1<=slot<=len(chain['origins']):
        raise ValueError('Slot must be in the locked schedule')
    header=read(prediction/'manifest.json')
    if (header['scope']!='source_only_inference' or header.get('outcome_paths') != []
            or header['freeze_sha256']!=sha(freeze_path) or header['slot']!=slot):
        raise ValueError('Unbound prediction, outcome path, or incorrect slot')
    expectations=FORECASTS | ({'buy_policy.joblib'} if 'buy_policy' in chain['roles'] else set())
    if set(header['forecast_sha256'])!=expectations:
        raise ValueError('Require predictions for every task in the candidate manifest')
    planned=timestamp(chain['origins'][slot-1])
    origin=timestamp(header['observed_origin_jst'])
    proof=source/'snapshot_evidence.json'
    if sha(proof)!=header['source_evidence_sha256']:
        raise ValueError('Prediction input evidence cannot be verified')
    # Use the existing reader, which verifies raw CSV and evidence hashes,
    # then check the observed clock rather than trusting a user-provided date.
    import sys
    from registration import ROOT
    sys.path.insert(0,str(ROOT/'decision_support_models/future_validation'))
    from snapshot_inputs import load_raw
    observed=pd.Timestamp(load_raw(source).last_observed_at.max()).tz_localize('Asia/Tokyo')
    if observed != pd.Timestamp(origin):
        raise ValueError('Origin differs from the source evidence')
    files={str((prediction/k).resolve()):h for k,h in header['forecast_sha256'].items()
           if Path(k).name==k}
    if len(files)!=len(header['forecast_sha256']) or not files:
        raise ValueError('Forecast paths must be source-local')
    verify_files(files)
    now=datetime.now(JST)
    allowed_capture(planned,origin,now,timestamp(chain['registered_at']))
    store(output,{'type':'sealed_origin_v1','freeze_sha256':sha(freeze_path),
                  'slot':slot,'observed_origin_jst':origin.isoformat(),'sealed_at':now.isoformat(),
                  'earliest_score_at':(origin+HORIZON).isoformat(),
                  'evidence':str(proof.resolve()),'evidence_sha256':sha(proof),
                  'forecast_manifest':str((prediction/'manifest.json').resolve()),
                  'forecast_manifest_sha256':sha(prediction/'manifest.json'),'forecast_files':files})


def verify_all(freeze_path, receipts, now=None):
    chain=open_freeze(freeze_path)
    if len(receipts)!=len(chain['origins']):
        raise ValueError('Every planned window is required, including failed captures')
    origin_end=None
    now=now or datetime.now(JST)
    expectations=FORECASTS | ({'buy_policy.joblib'} if 'buy_policy' in chain['roles'] else set())
    for i,path in enumerate(receipts,1):
        r=read(path)
        if r['type']!='sealed_origin_v1' or r['slot']!=i or r['freeze_sha256']!=sha(freeze_path):
            raise ValueError('Wrong window, duplicated slot, or modified freeze')
        observed=timestamp(r['observed_origin_jst'])
        actual_end=observed+HORIZON
        allowed_capture(timestamp(chain['origins'][i-1]),observed,timestamp(r['sealed_at']),
                        timestamp(chain['registered_at']))
        if ((origin_end is not None and observed<origin_end) or actual_end>now
                or timestamp(r['earliest_score_at'])!=actual_end):
            raise ValueError('Overlapping or immature label window')
        origin_end=actual_end
        verify_files({**r['forecast_files'],r['forecast_manifest']:r['forecast_manifest_sha256'],
                      r['evidence']:r['evidence_sha256']})
        header=read(Path(r['forecast_manifest']))
        if (header['scope']!='source_only_inference' or header.get('outcome_paths') != []
                or header['freeze_sha256']!=r['freeze_sha256'] or header['slot']!=i
                or timestamp(header['observed_origin_jst'])!=observed
                or header['source_evidence_sha256']!=r['evidence_sha256']
                or set(header['forecast_sha256'])!=expectations):
            raise ValueError('Sealed forecast manifest is incomplete or does not match its receipt')
        directory=Path(r['forecast_manifest']).parent
        if r['forecast_files']!={str((directory/k).resolve()):h
                                 for k,h in header['forecast_sha256'].items()}:
            raise ValueError('The receipt must bind all forecast files in its manifest')
    return {'status':'sealed_windows_ready_for_independent_label_verification','origins':len(receipts),
            'performance_verified':False,'production_promotion':False}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    cmds={'freeze':('components','plan','output'),'seal':('freeze','source','prediction','output'),
          'verify':('freeze',)}
    for name,paths in cmds.items():
        p=sub.add_parser(name)
        for v in paths:p.add_argument('--'+v,required=True,type=Path)
        if name=='seal':p.add_argument('--slot',required=True,type=int)
        if name=='verify':p.add_argument('--receipt',required=True,action='append',type=Path)
    a=cli.parse_args()
    if a.action=='freeze':freeze(a.components,a.plan,a.output)
    elif a.action=='seal':seal(a.freeze,a.slot,a.source,a.prediction,a.output)
    else:print(verify_all(a.freeze,a.receipt))
