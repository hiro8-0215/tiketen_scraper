"""Measure the paired effect of a learned saving correction on archived buy decisions."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from audit_thesis_evaluation import ROOT, VALIDATION, DAYS, check, read, sha
from audit_thesis_november import ARCHIVE, FIRST_OFFER, KEYS, PROFILES, ROUND, SOURCE, delta, hashes, load

POLICIES = ('market_only','market_residual','always_wait')
ACTION_KEY = KEYS+['profile','recipe']
OUTCOMES = ['true_state','true_alternative','first_alternative_savings']


def pair_actions(sealed, scored, values, outcomes):
    def normalize_actions(x, name):
        valid = x.loc[x[name].isin(POLICIES)].rename(columns={name:'recipe'})
        if (valid[ACTION_KEY].isna().any().any() or valid.duplicated(ACTION_KEY).any()
                or not valid.action.isin(['buy_now','wait']).all()
                or set(valid.recipe)!=set(POLICIES) or set(valid.profile)!=set(PROFILES)):
            raise ValueError('Unexpected or ambiguous fixed actions')
        return valid
    old,new = normalize_actions(sealed,'policy'),normalize_actions(scored,'recipe')
    cols = ACTION_KEY+['action']
    order = lambda x: x[cols].sort_values(ACTION_KEY).reset_index(drop=True)
    if not order(old).equals(order(new)):
        raise ValueError('Normalized sealed and scored actions differ')
    combined = values.merge(outcomes[KEYS+OUTCOMES],on=KEYS,validate='one_to_one',indicator=True,
                            suffixes=('','_verified'))
    if (not combined._merge.eq('both').all() or len(combined)!=len(values) or len(values)!=len(outcomes)
            or not combined.true_state.isin([-1,0,1,2]).all() or not combined.true_alternative.isin([-1,0,1]).all()
            or not all(combined[f].eq(combined[f+'_verified']).all() for f in OUTCOMES[:2])):
        raise ValueError('Savings and independent outcome evidence differ')
    yes = combined.true_alternative.eq(1)
    known = combined.true_alternative.ge(0)
    if (not np.array_equal(combined.loc[known,'potential_savings'].to_numpy(float),
                           np.where(yes[known],combined.loc[known,'first_alternative_savings'],0.))
            or combined.loc[~known,'potential_savings'].notna().any()):
        raise ValueError('Proxy label must use the first observed substitute, not the best later price')
    for name in ('market_only','market_residual'):
        p = combined[name+'_yen']
        if not (np.isfinite(p)&p.ge(0)&p.le(combined.source_price)).all():
            raise ValueError('Invalid saving prediction')
    actions = new.pivot(index=KEYS+['profile'],columns='recipe',values='action').reset_index()
    actions.columns.name=None
    paired=actions.merge(combined[KEYS+OUTCOMES+['potential_savings','market_only_yen','market_residual_yen']],
                         on=KEYS,how='left',validate='many_to_one',indicator=True)
    if (len(paired)!=len(combined)*len(PROFILES) or not paired._merge.eq('both').all()
            or paired[list(POLICIES)].isna().any().any() or not paired.always_wait.eq('wait').all()):
        raise ValueError('An evaluated action did not cover the same forecast cases')
    return paired


def score(rows, profile, success):
    if rows.empty or not rows.true_state.ge(0).all() or not rows.true_alternative.ge(0).all():
        raise ValueError('Only jointly known rows are eligible for point scoring')
    penalty, deletion = PROFILES[profile]
    lf = {k:delta(rows.assign(action=rows[k]),penalty,deletion,success)[0] for k in POLICIES}
    buy, _ = delta(rows.assign(action='buy_now'),penalty,deletion,success)
    # Ex post, impossible as a real policy; gives the most any binary rule could save on this proxy.
    oracle = np.minimum(buy,lf['always_wait'])
    diff = lf['market_residual']-lf['market_only']
    switched = rows.market_residual.ne(rows.market_only).to_numpy()
    if not (diff[~switched]==0).all():
        raise ValueError('Same decision cannot change the same proxy outcome')
    removed = [diff[rows.event_id.ne(e)].mean() for e in rows.event_id.unique() if rows.event_id.ne(e).any()]
    return {'proxy_yen':{k:float(v.mean()) for k,v in lf.items()},'residual_minus_market_yen':float(diff.mean()),
            'changed_rows_improved':int((diff<0).sum()),'changed_rows_worsened':int((diff>0).sum()),
            'changed_rows_tied':int((diff[switched]==0).sum()),
            'leave_one_event_out_delta_yen':[float(min(removed)),float(max(removed))] if removed else None,
            'wait_minus_hindsight_floor_yen':float((lf['always_wait']-oracle).mean())}


def audit(paired, comparison):
    results=[]
    for (h,profile),f in paired.groupby(['horizon_days','profile'],sort=True):
        g = f.loc[f.true_state.ge(0)&f.true_alternative.ge(0)]
        if g.empty:
            raise ValueError('The archived period has no jointly known cases')
        scenarios={}
        for q in (.5,.75):
            value=score(g,profile,q)
            saved=comparison['comparison']['buy'][str(h)]['profiles'][profile]
            for k,v in value['proxy_yen'].items():
                check(v,saved[k]['loss'][str(q)]['mean_regret_yen'],f'{h}/{profile}/{q}/{k}')
            scenarios[str(q)]=value
        switched=lambda x:int(x.market_residual.ne(x.market_only).sum())
        results.append({'days':int(h),'profile':profile,'all_rows':len(f),'joint_known':len(g),
                        'joint_known_events':int(g.event_id.nunique()),'changed_all':switched(f),'changed_known':switched(g),
                        'market_only_to_residual':{f'{before}->{after}':int(n) for (before,after),n in
                           g.groupby(['market_only','market_residual']).size().items()},
                        'first_saving_mae_yen':{k:float((g[k+'_yen']-g.potential_savings).abs().mean())
                                               for k in POLICIES[:2]},'scenarios':scenarios})
    if {(v['days'],v['profile']) for v in results}!={(h,p) for h in DAYS for p in PROFILES}:
        raise ValueError('Missing recipe profile or horizon')
    return results


def run(output):
    report,_,pins,_=load()
    get=lambda folder,name:joblib.load(folder/(name+'.joblib'))
    # Reuse the exact frozen identity mapping for public IDs vs the scored physical keys.
    sys.path.insert(0,str(VALIDATION.parent))
    from demand_rank_candidate import logical_key
    from snapshot_inputs import pair_identities
    identity_proof=ARCHIVE/'normalized_snapshots.json'
    record=read(identity_proof)
    identity_pins={Path(p):h for p,h in record['files'].items()}
    hashes(identity_pins)
    pins.update(identity_pins)
    pins[identity_proof]=sha(identity_proof)
    aliases=pair_identities([Path(record[k]) for k in ('source','target')])
    sealed=get(SOURCE,'buy_origin_actions')
    unique=sealed[['event_id','ticket_id']].drop_duplicates()
    unique=unique.assign(_canonical=[logical_key(e,t,aliases) for e,t in zip(unique.event_id,unique.ticket_id)])
    normalized=sealed.merge(unique,on=['event_id','ticket_id'],validate='many_to_one')
    normalized['ticket_id']=normalized.pop('_canonical')
    paired=pair_actions(normalized,get(ROUND,'policies'),get(ROUND,'savings_estimates'),get(FIRST_OFFER,'outcomes'))
    result={'schema':'thesis_archived_buy_savings_increment_v1','jst':report['jst'],
            'input_sha256':{str(p.relative_to(ROOT)):v for p,v in pins.items()},
            'scope':'learned correction to first-offer savings, not Model16 ablation or real purchases',
            'only_savings_estimate_changed_in_shared_cost_rule':True,'scenarios_are_not_measured_success_rates':True,
            'profiles':audit(paired,report)}
    hashes(pins)
    with output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    return result


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True,type=Path)
    for o in run(ap.parse_args().output)['profiles']:
        if o['profile']=='balanced':
            print(o['days'], {k:o[k] for k in ('joint_known','changed_known','first_saving_mae_yen','scenarios')})
