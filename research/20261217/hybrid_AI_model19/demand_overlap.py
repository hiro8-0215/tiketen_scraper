"""Verify a demand fit and recover the listing/text groups used by its trees."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from downstream import HORIZONS, ROOT, VALIDATION, fit_one, forecast
from registration import BASELINE, read, read_registration, sha
from stable_inventory import feature_set


def entered_intervals(frame):
    y=frame[[f'state_{h}d' for h in HORIZONS]].to_numpy(int)
    if not np.isin(y,[-1,0,1,2]).all():
        raise ValueError('Unknown demand label encoding')
    previous=np.column_stack([np.zeros(len(frame),dtype=int),y[:,:-1]])
    return (previous==0)&(y>=0)


def keys(frame):
    e=frame.event_id.astype(str)
    code=frame.ticket_id.astype(str)
    return pd.Series([ticket if ticket.startswith((event+'|ticket:',event+'|created:'))
                      else event+'|ticket:'+ticket for event,ticket in zip(e,code)],index=frame.index)


def text_groups(frame):
    normalized=frame.raw_description.fillna('').astype(str).str.replace(r'\s+','',regex=True).str.lower()
    return normalized.map(lambda desc:hashlib.sha256(desc.encode('utf-8')).hexdigest() if desc else '')


def develop_index(frame, mapping):
    # The input cohort has at least one mature state. A subset actually has a
    # proven previous active state and therefore contributes to the fit.
    if frame[['event_id','ticket_id']].isna().any().any():
        raise ValueError('Missing physical ID in the demand fit')
    used=entered_intervals(frame)
    model_rows=frame.loc[used.any(axis=1)]
    trained=set(keys(model_rows))
    known={mapping.get(k,k) for k in trained}
    expanded=trained|known|{key for key,logical in mapping.items() if logical in known}
    desc=set(text_groups(model_rows))-{''}
    return {'id_keys':sorted(expanded), 'text_sha256':sorted(desc),
            'train_rows':len(frame),'used_rows':len(model_rows),
            'interval_rows':used.sum(0).astype(int).tolist(),'physical_groups':len(known)}


def overlap(frame, mapping, registry):
    key=keys(frame)
    seen=set(registry['id_keys'])
    asof={mapping.get(k,k) for k in seen}
    identity=key.isin(seen)|key.map(lambda k:mapping.get(k,k)).isin(asof)
    text=text_groups(frame).isin(registry['text_sha256'])
    return pd.DataFrame({'seen_id':identity,'seen_text':text},index=frame.index)


def checked_links(hashes):
    links=[(Path(path),digest) for path,digest in hashes.items() if Path(path).name=='identity_links.csv']
    if not links or any(sha(path)!=digest for path,digest in links):
        raise ValueError('The archived identity link proof was changed or is absent')
    return [pd.read_csv(path,dtype=str).fillna('') for path,_ in links]


def build(candidate, output):
    sys.path[:0]=[str(ROOT/'decision_support_models/demand_state_model'),str(VALIDATION)]
    from train_decision_refresh import load_pack,matured,old_feature_schema
    from pooled_demand_hazard import interval_training
    from snapshot_inputs import identity_map
    report=read(candidate/'report.json')
    proof=report['contract']
    model_path=candidate/'weights.joblib'
    if (report['status']!='not_promoted' or proof['recipe']!='no_discovery'
            or proof['protocol']!=read_registration()['inputs']['protocol_sha256']
            or sha(model_path)!=report['weights_sha256']):
        raise ValueError('Wrong stored demand candidate')
    pinned=proof['inputs']
    if any(sha(Path(p))!=h for p,h in pinned.items()):
        raise ValueError('The original fit inputs or code are no longer identical')
    old,=[Path(p) for p in pinned if Path(p).name=='demand_observed.joblib']
    link_frames=checked_links(read(old.with_suffix('.manifest.json'))['input_hashes'])
    old_data=joblib.load(old)
    sources=[(old_data,pd.Timestamp(old_data.attrs['observation_cutoff']))]
    for folder in [Path(p).parent for p in pinned if Path(p).name=='features.joblib']:
        f,meta,end,_=load_pack(folder,'demand')
        sources.append((f,end))
        link_frames+=checked_links(read(Path(meta['scope'])/'normalized_snapshots.json')['files'])
    cut=pd.Timestamp(proof['training_cutoff_jst'])
    if max(t for _,t in sources)!=cut:
        raise ValueError('The reconstruction must stop at the recorded cutoff')
    frame=pd.concat([matured(f,'demand',cut,end) for f,end in sources],ignore_index=True)
    if len(frame)!=proof['fit_rows'] or frame.duplicated(['landmark_at','event_id','ticket_id']).any():
        raise ValueError('The original demand fit rows do not match')
    n,c=old_feature_schema(joblib.load(ROOT/BASELINE['demand_comparators']),'demand')
    n,c=feature_set(n,c,'no_discovery')
    refit=fit_one(frame,'demand',n,c,4)
    original=joblib.load(model_path)
    op,rp=(x['model'].named_steps for x in (original,refit))
    if (original['feature_columns']!=n+c or
            op['model'].booster_.model_to_string()!=rp['model'].booster_.model_to_string()):
        raise ValueError('The demand trees did not reproduce exactly')
    interval,_=interval_training(frame,n+c)
    matrix=interval[n+c+['interval_start_day','interval_end_day']]
    a,b=op['prepare'].transform(matrix),rp['prepare'].transform(matrix)
    exact=(a.shape==b.shape and ((a!=b).nnz==0 if hasattr(a,'nnz') else np.array_equal(a,b,equal_nan=True)))
    if not exact:
        raise ValueError('Demand preprocessing did not reproduce on the fit intervals')
    np.testing.assert_array_equal(forecast(original,frame.iloc[-150:]),forecast(refit,frame.iloc[-150:]))
    aliases=identity_map(link_frames)
    result=develop_index(frame,aliases)
    if sha(model_path)!=report['weights_sha256']:
        raise ValueError('Saved model changed during reconstruction')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m19_demand_roster_',dir=output.parent) as temp:
        stage=Path(temp)/'written'
        stage.mkdir()
        dest=stage/'identities.joblib'
        joblib.dump(result,dest,compress=3)
        summary={'status':'demand_fit_reproduced_exactly','model_sha256':report['weights_sha256'],
                 'index_sha256':sha(dest),'protocol_sha256':proof['protocol'],
                 'training_cutoff_jst':str(cut),'verified_matrix_shape':list(a.shape),
                 'counts':{k:len(v) if k in ('id_keys','text_sha256') else v for k,v in result.items()},
                 'adoption_verified':False}
        (stage/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        stage.rename(output)
    return summary


def load_roster(folder, weights_sha):
    meta=read(folder/'report.json')
    path=folder/'identities.joblib'
    if (meta['status']!='demand_fit_reproduced_exactly' or meta['model_sha256']!=weights_sha
            or meta['index_sha256']!=sha(path)
            or meta['protocol_sha256']!=read_registration()['inputs']['protocol_sha256']):
        raise ValueError('The demand fit scope is not verified for the supplied weight')
    return joblib.load(path),meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(build(a.candidate.resolve(),a.output.resolve()),indent=2))
