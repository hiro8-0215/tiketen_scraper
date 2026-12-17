"""Pre-frozen development registries and evaluation-only identity exclusions."""
import hashlib
from pathlib import Path
import re
import unicodedata

import joblib
import pandas as pd

from registration import BASELINE, ROOT, read, sha

SITE=['event_id','ticket_id']
TASK_MEMBERS={
    'reference_price':{'candidate','frozen_model16','frozen_model18'},
    'conditional_sale_price':{'candidate'},
    'demand':{'candidate','archived_multiclass_recipe','fixed_training_prior',
              'matching_candidate_without_price'},
    'alternative':{'candidate','archived_independent_recipe','fixed_training_prior',
                   'matching_candidate_without_price'},
}
BASE_FOR_MEMBER={'frozen_model16':'model16_weights','frozen_model18':'model18_weights',
                 'archived_multiclass_recipe':'demand_comparators',
                 'archived_independent_recipe':'alternative_comparators'}


def pinned_file(files,path):
    p=Path(path).resolve()
    if str(p) not in files or sha(p)!=files[str(p)]:
        raise ValueError(f'Overlap evidence is missing, changed or not frozen: {p.name}')
    return p


def jst(value):
    moment=pd.Timestamp(value)
    if pd.isna(moment):
        raise ValueError('A development cutoff is required')
    return moment.tz_localize('Asia/Tokyo') if moment.tzinfo is None else moment.tz_convert('Asia/Tokyo')


def get_member(files, spec, task, member, roles, protocol, cutoff):
    asset=pinned_file(files,spec['registry'])
    receipt=read(pinned_file(files,spec['receipt']))
    if receipt['protocol_sha256']!=protocol or receipt['index_sha256']!=files[str(asset)]:
        raise ValueError('Registry receipt does not match the frozen protocol or index')
    end=receipt.get('development_data_through_jst') or receipt.get('training_cutoff_jst')
    if end is None or jst(end)>jst(cutoff):
        raise ValueError('Development scope does not mature before the declared freeze cutoff')
    weight=pinned_file(files,spec['weight'])
    required_path=roles[task] if member=='candidate' else None
    if member in BASE_FOR_MEMBER:
        required_path=ROOT/BASELINE[BASE_FOR_MEMBER[member]]
    if required_path is not None and Path(required_path).resolve()!=weight:
        raise ValueError('Fit scope does not cover the declared candidate or registered comparator')
    status=receipt['status']
    payload=joblib.load(asset)
    if status=='both_price_fits_reproduced_exactly':
        data=payload[task]
        expected=receipt['model_sha256'][task]
    elif status=='demand_fit_reproduced_exactly' and task=='demand':
        data=payload
        expected=receipt['model_sha256']
    elif status=='development_scope_reproduced':
        if receipt['task']!=task or receipt['member']!=member:
            raise ValueError('The reconstructed development scope covers another task or comparator')
        data=payload
        expected=receipt['model_sha256']
    else:
        raise ValueError('Unsupported or unverified overlap evidence')
    if expected!=files[str(weight)]:
        raise ValueError('The development scope was verified for a different model')
    return data


def registries(roles, files, protocol, cutoff):
    contract=read(pinned_file(files,roles['feature_contract']))
    scopes=contract.get('development_overlap',{})
    required={**TASK_MEMBERS,**({'buy_policy':{'candidate'}} if 'buy_policy' in roles else {})}
    if set(scopes)!=set(required):
        raise ValueError('Every enabled task needs a frozen development-overlap scope')
    result={}
    for task,members in required.items():
        if set(scopes[task])!=members:
            raise ValueError(f'{task}: candidate and each learned comparator need development scopes')
        result[task]=[get_member(files,entry,task,member,roles,protocol,cutoff)
                      for member,entry in scopes[task].items()]
    if 'buy_policy' in result:
        result['buy_policy']+=result['reference_price']+result['demand']+result['alternative']
    return result


def key_matches(keys, identities, banned):
    # Older price models saved some share codes globally without event names.
    # The exact membership is known; conservatively exclude a matching code
    # in any event, including when identified through a verified alias.
    direct={k for k in banned if not k.startswith('ticket:')}
    unscoped={k.removeprefix('ticket:') for k in banned if k.startswith('ticket:')}
    canon={identities.get(k,k) for k in direct}
    if unscoped:
        canon|={value for key,value in identities.items()
                if '|ticket:' in key and key.split('|ticket:',1)[1] in unscoped}
    return (keys.isin(direct)|keys.str.split('|ticket:',n=1,regex=False).str[-1].isin(unscoped)
            |keys.map(lambda k:identities.get(k,k)).isin(canon))


def mask_learning_overlap(active, as_of, later_links, scopes):
    """Future links may only remove rows from scoring, never change predictions."""
    ids=active.event_id.astype(str)+'|ticket:'+active.ticket_id.astype(str)
    text=active.raw_description.fillna('').astype(str).str.replace(r'\s+','',regex=True).str.lower()
    hashes={n:text.map(lambda s:hashlib.new(n,s.encode('utf-8')).hexdigest())
            for n in ('sha1','sha256')}
    if any(data.get('text_sha256_nfkc') for rosters in scopes.values() for data in rosters):
        normalized=active.raw_description.fillna('').map(
            lambda v:' '.join(unicodedata.normalize('NFKC',str(v)).casefold().split()))
        hashes['sha256_nfkc']=normalized.map(lambda s:hashlib.sha256(s.encode()).hexdigest() if s else '')
    table=active[SITE].copy()
    audit={}
    for task, rosters in scopes.items():
        banned={key for data in rosters for key in data['id_keys']}
        if not banned:
            raise ValueError(f'No verified identity scope for {task}')
        text_match=pd.Series(False,index=active.index)
        for column,algo in (('text_hashes','sha1'),('text_sha256','sha256'),('text_sha256_nfkc','sha256_nfkc')):
            values={value for data in rosters for value in data.get(column,[])}
            if not values:
                continue
            if any(not re.fullmatch(r'[0-9a-f]{'+str(hashlib.new(algo.split('_')[0]).digest_size*2)+'}',v) for v in values):
                raise ValueError('Invalid training-text hashes')
            text_match|=hashes[algo].isin(values)&text.ne('')
        prior=key_matches(ids,as_of,banned)|text_match
        verified=key_matches(ids,later_links,banned)
        new=verified&~prior
        table[task]=prior|verified
        audit[task]={'origin_overlap':int(prior.sum()),'learned_after_origin_id_links':int(new.sum()),
                     'all_excluded_source_rows':int(table[task].sum())}
    return table,audit


def mask_for_score(frame, exclusions, task):
    if frame.served.isna().any() or not pd.api.types.is_bool_dtype(frame.served):
        raise ValueError('Sealed served flags must be boolean')
    flags=exclusions[SITE+[task]].rename(columns={task:'_exclude_overlap'})
    x=frame.assign(_order=range(len(frame))).merge(flags,on=SITE,how='left',validate='many_to_one')
    if x._exclude_overlap.isna().any() or len(x)!=len(frame):
        raise ValueError('The exact source cohort requires overlap flags')
    x=x.sort_values('_order')
    originally_served=x.served.copy()
    x['served']=originally_served&~x._exclude_overlap
    summary={'prediction_rows_served_before_overlap':int(originally_served.sum()),
             'prediction_rows_removed_from_score':int((originally_served&x._exclude_overlap).sum()),
             'prediction_rows_served_for_score':int(x.served.sum())}
    return x.drop(columns=['_order','_exclude_overlap']),summary
