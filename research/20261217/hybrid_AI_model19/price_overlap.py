"""Reconstruct the exact price candidates' fit roster before excluding overlap."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from price_origin import REFERENCE_RECIPE, matched_weights
from registration import read, read_registration, sha
from temporal_price import fit as fit_reference
from ask_refresh import WINDOW, build_cases, fit as fit_conditional, load_manual, read_history
from snapshot_inputs import canonical_frame, identity_map, load_raw
from holdout_endpoint_audit import fresh_active


def roster(cases, identities):
    ids=set(cases.logical_id)
    groups=set(cases.duplicate_group)
    if not ids or not groups or pd.isna(cases[['logical_id','duplicate_group']]).any().any():
        raise ValueError('A fit roster must have stable IDs and text groups')
    return {'trained_identities':sorted(ids),
            'id_keys':sorted(ids|{key for key,canonical in identities.items() if canonical in ids}),
            'text_hashes':sorted(groups),'rows':len(cases)}


def overlap(source, identity, frozen):
    """Use only the source's as-of aliases; never read a future alias in inference."""
    banned=set(frozen['id_keys'])
    duplicate=set(frozen['text_hashes'])
    mapped={logical for token,logical in identity.items() if token in banned}
    key=source.event_id.astype(str)+'|ticket:'+source.ticket_id.astype(str)
    text=source.raw_description.fillna('').astype(str).str.replace(r'\s+','',regex=True).str.lower()
    # Do not treat generic/empty text as a new independent example.
    signature=text.map(lambda value:hashlib.sha1(value.encode('utf-8')).hexdigest())
    return pd.DataFrame({'seen_id':key.isin(banned)|key.map(identity).isin(mapped),
                         'seen_text':signature.isin(duplicate)},index=source.index)


def contract_inputs(a,b):
    keys=('inputs','cutoff_jst','manual','manual_capture')
    if any(a[k]!=b[k] for k in keys):
        raise ValueError('Price candidates require their exact fit inputs, not substitute data')
    code={**a['code'],**b['code']}
    if any(sha(Path(p))!=h for p,h in code.items()):
        raise ValueError('Training code changed since the weights were fit')
    return a['inputs']


def build(prepared, manual, ref_path, cond_path, output):
    reg=read_registration()
    ref,proof_ref=matched_weights(ref_path,'candidates.joblib')
    cond,proof_cond=matched_weights(cond_path,'candidate.joblib')
    rc=proof_ref['contract']; cc=proof_cond['contract']
    expected=contract_inputs(rc,cc)
    if rc['criteria']!=reg['inputs']['protocol_sha256']:
        raise ValueError('Reference weights do not match the registered criteria')
    cutoff=pd.Timestamp(rc['cutoff_jst'])
    masters,info=load_manual(manual)
    if rc['manual']!=info['contract']['new'] or rc['manual_capture']!=info['feature_capture_jst']:
        raise ValueError('Wrong frozen manual revision for reconstruction')
    arms=[Path(p).parent for p in expected if Path(p).name=='snapshot_evidence.json']
    snapshots,ids,observed=read_history(prepared,arms,cutoff)
    if observed!=expected:
        raise ValueError('Raw historical inputs differ from the original fit hashes')
    cases,_=build_cases(snapshots,ids,masters)
    final_ref=cases.loc[cases.available_at.le(cutoff)].copy()
    final_cond=final_ref.loc[final_ref.origin.le(cutoff-WINDOW)]
    if len(final_cond)!=proof_cond['train_rows'] or cond['name']!='residual':
        raise ValueError('Unexpected conditional fit population or recipe')
    if len(set(final_cond.logical_id))!=proof_cond['train_distinct_listing_ids']:
        raise ValueError('Conditional physical-ID count differs from the saved fit')
    # A matching number of rows is insufficient: require the stored float
    # trees to be fully reproduced using these specific rows and targets.
    trial=fit_reference(final_ref,REFERENCE_RECIPE).booster_.model_to_string()
    if trial!=ref['recipes'][REFERENCE_RECIPE].booster_.model_to_string():
        raise ValueError('Reference fit could not be reproduced exactly')
    trial2=fit_conditional(final_cond,cond['name'])['model'].booster_.model_to_string()
    if trial2!=cond['model'].booster_.model_to_string():
        raise ValueError('Conditional fit could not be reproduced exactly')
    bundle={'reference_price':roster(final_ref,ids),'conditional_sale_price':roster(final_cond,ids)}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m19_roster_',dir=output.parent) as temp:
        stage=Path(temp)/'result'
        stage.mkdir()
        out=stage/'identities.joblib'
        joblib.dump(bundle,out,compress=3)
        report={'status':'both_price_fits_reproduced_exactly','training_cutoff_jst':str(cutoff),
                'protocol_sha256':rc['criteria'],'index_sha256':sha(out),
                'model_sha256':{x:sha(w) for x,w in (
                    ('reference_price',ref_path/'candidates.joblib'),
                    ('conditional_sale_price',cond_path/'candidate.joblib'))},
                'roster_counts':{target:{k:(len(v) if isinstance(v,list) else v)
                                           for k,v in data.items()} for target,data in bundle.items()},
                'outcome_predictions_verified':False,'production_promotion':False}
        (stage/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        stage.rename(output)
    return report


def load_roster(bundle, *, expected_models=None):
    report=read(bundle/'report.json')
    data=bundle/'identities.joblib'
    if report['status']!='both_price_fits_reproduced_exactly' or sha(data)!=report['index_sha256']:
        raise ValueError('Unverified fit roster')
    if expected_models is not None and report['model_sha256']!=expected_models:
        raise ValueError('Overlap roster was reconstructed for different weights')
    if read_registration()['inputs']['protocol_sha256']!=report['protocol_sha256']:
        raise ValueError('Overlap roster is not bound to the registered protocol')
    return joblib.load(data),report


def audit(source, bundle):
    table,report=load_roster(bundle)
    proof=source/'snapshot_evidence.json'
    pinned=sha(proof)
    raw=load_raw(source)
    if sha(proof)!=pinned:
        raise ValueError('The overlap source evidence changed')
    identity=identity_map([raw])
    start=raw.last_observed_at.max()
    active=fresh_active(canonical_frame(raw,identity),start)
    counts={}
    for task, registry in table.items():
        flags=overlap(active,identity,registry)
        counts[task]={'seen_id':int(flags.seen_id.sum()),'seen_text':int(flags.seen_text.sum()),
                      'at_least_one':int(flags.any(axis=1).sum()),'fresh_source_count':len(flags)}
    return {'status':'overlap_audit_not_accuracy','origin_jst':str(start),'evaluated_outcomes':False,
            'strictly_after_training_cutoff':bool(start>pd.Timestamp(report['training_cutoff_jst'])),
            'counts':counts}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='action', required=True)
    b=s.add_parser('build')
    for k in ('prepared','manual','reference','conditional','output'):
        b.add_argument('--'+k,type=Path,required=True)
    a=s.add_parser('audit')
    for k in ('source','bundle'):
        a.add_argument('--'+k,type=Path,required=True)
    v=p.parse_args()
    if v.action=='build':
        result=build(v.prepared.resolve(),v.manual.resolve(),v.reference.resolve(),v.conditional.resolve(),v.output.resolve())
    else:
        result=audit(v.source.resolve(),v.bundle.resolve())
    print(json.dumps(result,indent=2))
