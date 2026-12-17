"""Reproduce old decision controls and save their original development scope."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from demand_overlap import checked_links, keys, text_groups
from downstream import HORIZONS,ROOT,VALIDATION
from registration import BASELINE,read,read_registration,sha

MEMBER={'demand':'archived_multiclass_recipe','alternative':'archived_independent_recipe'}
MODEL_DIR={'demand':'demand_state_model','alternative':'alternative_arrival_model'}


def registry(frame, aliases):
    if frame[['event_id','ticket_id','raw_description']].empty or frame[['event_id','ticket_id']].isna().any().any():
        raise ValueError('No verified control development scope')
    trained=set(keys(frame))
    logical={aliases.get(k,k) for k in trained}
    return {'id_keys':sorted(trained|logical|{k for k,v in aliases.items() if v in logical}),
            'text_sha256':sorted(set(text_groups(frame))-{''})},len(logical)


def pipeline_check(stored,new,x):
    a,b=(p.named_steps for p in (stored,new))
    if a['model'].booster_.model_to_string()!=b['model'].booster_.model_to_string():
        raise ValueError('Archived comparator tree did not reproduce')
    left,right=(p['prepare'].transform(x) for p in (a,b))
    if left.shape!=right.shape or (hasattr(left,'nnz') and (left!=right).nnz
            or not hasattr(left,'nnz') and not np.array_equal(left,right,equal_nan=True)):
        raise ValueError('Archived comparator input encoding did not reproduce')
    return list(left.shape)


def save_index(folder, data, report):
    folder.mkdir()
    path=folder/'identities.joblib'
    joblib.dump(data,path,compress=3)
    result={**report,'status':'development_scope_reproduced','index_sha256':sha(path),
            'id_keys':len(data['id_keys']),'text_groups':len(data['text_sha256']),
            'production_promotion':False}
    (folder/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def run(kind, output):
    if output.exists():
        raise FileExistsError(output)
    sys.path[:0]=[str(ROOT/'decision_support_models'/MODEL_DIR[kind]),str(VALIDATION)]
    from alternative_horizon_candidate import fit_estimator
    from demand_rank_candidate import EXCLUDED,make_models
    from features import feature_profiles
    from freeze_holdout_decision_models import BASE,horizon_counts
    from snapshot_inputs import identity_map
    weight=ROOT/BASELINE[f'{kind}_comparators']
    report_path=weight.with_name('report.json')
    report=read(report_path)
    spec=report['contract']
    locked=read_registration()['inputs']
    if (report['status']!='frozen_unscored' or report['holdout_files_read']!=0 or spec['kind']!=kind
            or spec['baseline']!=BASE[kind] or tuple(spec['horizons'])!=HORIZONS
            or report['model_sha256']!=locked['baseline_sha256'][f'{kind}_comparators']):
        raise ValueError('The archived comparison contract is not the preregistered model')
    receipt_sha=sha(report_path)
    guards=spec['files']
    if any(sha(Path(p))!=h for p,h in guards.items()):
        raise ValueError('An original archived training input changed')
    train_path,=[Path(p) for p in guards if Path(p).name==f'{kind}_observed.joblib']
    train=joblib.load(train_path)
    cutoff=pd.Timestamp(report['training_cutoff_jst'])
    counts=horizon_counts(train,kind,cutoff)
    if (pd.Timestamp(train.attrs['observation_cutoff'])!=cutoff
            or len(train)!=report['training_rows'] or counts!=report['confirmed_labels_by_horizon']):
        raise ValueError('The archived training cohort does not reproduce')
    source_manifest=read(train_path.with_suffix('.manifest.json'))
    identity_guards={p:h for p,h in source_manifest['input_hashes'].items()
                     if Path(p).name=='identity_links.csv'}
    aliases=identity_map(checked_links(identity_guards))
    selected=joblib.load(weight)[BASE[kind]]
    n,c=feature_profiles(train.drop(columns=list(EXCLUDED.intersection(train))))['semantic']
    if n+c!=selected['features']:
        raise ValueError('Archived control feature contract does not reproduce')
    checks={}
    for h in HORIZONS:
        label=train[f'{"state" if kind=="demand" else "alternative"}_{h}d']
        known=label.ge(0)
        x,y=train.loc[known,n+c],label.loc[known].astype(int)
        if kind=='demand':
            model,=make_models(BASE[kind],n,c,x,y.to_numpy(int),spec['threads'])
            saved,=selected['estimators'][str(h)]
        else:
            model=fit_estimator(n,c,x,y,spec['threads'])
            saved=selected['estimators'][str(h)]
        checks[str(h)]=pipeline_check(saved,model,x)
        print(f'{MEMBER[kind]}: {h}d, {len(x):,} rows, encoding and trees matched',flush=True)
    all_guards={**guards,**identity_guards,str(report_path):receipt_sha,str(weight):report['model_sha256']}
    if any(sha(Path(p))!=h for p,h in all_guards.items()):
        raise ValueError('Archived inputs changed while constructing the scope')
    data,physical_count=registry(train,aliases)
    spec={'task':kind,'protocol_sha256':locked['protocol_sha256'],
          'development_data_through_jst':str(cutoff),'development_rows':len(train),
          'physical_ids':physical_count,'inputs_sha256':all_guards,
          'scope_basis':'all historical development rows; any learned comparator excludes an overlapping source',
          'label_basis':('archived demand states' if kind=='demand' else
                         'legacy alternative definition; not ground truth for Model19 same-performance evaluation')}
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m19_ctrl_',dir=output.parent) as scratch:
        stage=Path(scratch)/'result'
        stage.mkdir()
        archived=save_index(stage/MEMBER[kind],data,{**spec,'member':MEMBER[kind],
                            'model_sha256':report['model_sha256'],'refit_encoding_shapes':checks})
        results={MEMBER[kind]:{k:archived[k] for k in ('development_rows','physical_ids','id_keys','text_groups')}}
        if kind=='demand':
            from scale_compare import prior_for
            prior=prior_for(train,'demand')
            freq_path=stage/'demand_prior.json'
            plan={'task':'demand','horizons':list(HORIZONS),'definition':'Laplace counts, cumulative projection',
                  'counts':counts,'probabilities':prior.tolist(),
                  'training_cutoff_jst':str(cutoff),'observations_after_cutoff_used':False}
            freq_path.write_text(json.dumps(plan,indent=2,allow_nan=False),encoding='utf-8')
            receipt=save_index(stage/'fixed_training_prior',data,{**spec,'member':'fixed_training_prior',
                               'model_sha256':sha(freq_path),'input_model':freq_path.name})
            results['fixed_training_prior']={'probabilities':plan['probabilities'],
                                              'index_sha256':receipt['index_sha256']}
        stage.rename(output)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=tuple(MEMBER),required=True)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.kind,a.output.resolve()),indent=2))
