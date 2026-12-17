"""Re-evaluate explicit outcome definitions on the pinned Nov 27–Dec 4 window."""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from alternative_endpoints import alternatives, buy_labels
from endpoint_labels import (
    ActiveObservationIndex, WINDOWS, canonical_frame, fresh_active, identity_map,
    load_raw, local, outcome_tables, proof, terminal, usable_polls,
)
from registration import HERE, read, sha
from remote_development_labels import (
    CHANGES, OBS, arrivals, label_counts, names_for, observation_records, pinned_endpoint, window,
)
from remote_snapshot_frame import assemble

REFERENCE = HERE/'artifacts/development_labels_20261127_20261204_turnover_guard.json'
KEYS = ['slot','event_id','ticket_id','horizon_days']


def sale_by_deadline(show, deadline, origin, code, at, minimum_active_after):
    """Positive confirmed sale, observed competing withdrawal, or verified continued listing."""
    if pd.isna(show) or show <= origin:
        return -1,'performance_clock_unverified'
    cutoff=min(show,deadline)
    if code==1 and origin<at<=deadline and at<show:
        return 1,'sale_confirmed_before_show_and_by_horizon'
    if code==2 and origin<at<=deadline and at<show:
        return 0,'confirmed_withdrawal_as_competing_outcome'
    seen=minimum_active_after(cutoff)
    if seen is not None and seen>=cutoff and (
            code not in (1,2) or pd.notna(at) and seen<at):
        return 0,'same_active_listing_witness_at_or_after_cutoff'
    return -1,'no_verified_terminal_or_active_at_cutoff'


def sale_tables(initial,future,polls,start,end,slot=1):
    source=fresh_active(canonical_frame(initial),start)
    ids=identity_map([initial,future])
    keys=[ids[f'{e}|ticket:{t}'] for e,t in zip(source.event_id,source.ticket_id)]
    collisions={key for key,n in Counter(keys).items() if n>1}
    later=canonical_frame(future,ids).set_index('logical_id',verify_integrity=True)
    index=ActiveObservationIndex(usable_polls(polls),ids,cutoff=end,wanted=set(keys)-collisions)
    rows=[]
    for item,key in zip(source.itertuples(index=False),keys):
        linked=later.loc[key] if key not in collisions and key in later.index else None
        code,at=terminal(linked) if linked is not None else (-1,pd.NaT)
        def witness(cutoff):
            if linked is None or (linked.status in ('sold','deleted') and (
                    code<0 or at<=cutoff)):
                return None
            return index.active_after(key,cutoff)
        for h in WINDOWS:
            deadline=start+pd.Timedelta(days=h)
            if linked is None:
                y,why=-1,'ambiguous_identity' if key in collisions else 'no_linked_outcome_row'
            else:
                y,why=sale_by_deadline(item.performance_at,deadline,start,code,at,witness)
            rows.append({'slot':slot,'event_id':item.event_id,'ticket_id':item.ticket_id,
                         'horizon_days':h,'outcome':y,'reason':why,
                         'performance_by_deadline':bool(pd.notna(item.performance_at) and
                                                        item.performance_at<=deadline)})
    return pd.DataFrame(rows)


def summarize(frame):
    result={}
    for h,f in frame.groupby('horizon_days'):
        counts=f.outcome.value_counts()
        if not len(f) or not set(counts.index)<={-1,0,1,2}:
            raise ValueError('Unexpected label population')
        known=int(f.outcome.ge(0).sum())
        result[str(h)]={'total':len(f),'confirmed':known,
                        'confirmed_rate':known/len(f),'unknown':int(counts.get(-1,0)),
                        'counts':{str(i): int(counts.get(i,0)) for i in (0,1,2)},
                        'confirmed_events':int(f.loc[f.outcome.ge(0),'event_id'].nunique()),
                        'positive_events':int(f.loc[f.outcome.eq(1),'event_id'].nunique())}
        if 'reason' in f:
            result[str(h)].update(reasons={k:int(n) for k,n in f.reason.value_counts().items()},
                sold_before_early_performance=int((f.outcome.eq(1)&f.performance_by_deadline).sum()))
    return result


def joint_proxy(demand,alternative):
    # Keep the original outcome state for the existing balanced-proxy formula.
    joined=buy_labels(demand.rename(columns={'outcome':'outcome_demand'}),
                      alternative.rename(columns={'outcome':'outcome_alternative'}))
    report={}
    for h,g in joined.groupby('horizon_days'):
        both=g[g.true_state.ge(0)&g.true_alternative.ge(0)]
        item={'total':len(g),'joint_confirmed':len(both),'offer_confirmed':int(both.true_alternative.eq(1).sum()),
              'events':int(both.event_id.nunique()),'illustrative_balanced_baselines_only':{}}
        if not both.empty:
            savings=both.first_offer_savings
            if savings.isna().any() or savings.lt(0).any():
                raise ValueError('Cannot score without a certified first offer')
            miss=7500*(both.true_state.eq(1).astype(float)+.35*both.true_state.eq(2).astype(float))
            for q in (.5,.75):
                item['illustrative_balanced_baselines_only'][str(q)]={
                    'always_buy_proxy_loss_yen':float((q*savings).mean()),
                    'always_wait_proxy_loss_yen':float((miss*(1-q*both.true_alternative)).mean())}
        report[str(h)]=item
    return report


def normalize_counts(item):
    return {h:{k:v for k,v in counts.items() if v} for h,counts in item.items()}


def run(source,clone):
    prior=read(REFERENCE)
    source_proof,digest,commit=proof(source)
    if sha(source_proof)!=prior['origin_receipt_sha256'] or commit!=prior['origin_commit']:
        raise ValueError('The source must be the preserved origin from the original Dec 4 test')
    endpoint=prior['endpoint_commit']
    print('復元: 固定した11/27入力と12/4保存版',flush=True)
    initial=load_raw(source)
    entries,read_blob=pinned_endpoint(endpoint,clone)
    future,manifest=assemble(entries,read_blob)
    start,end=window(initial,future)
    if (manifest['csv_hashes']!=prior['endpoint_master_sha256']
            or (local(start).isoformat(),local(end).isoformat())!=
               (prior['observed_origin_jst'],prior['verified_through_jst'])):
        raise ValueError('Clock or CSV differs from the original Dec 4 test')
    utc=lambda t:local(t).tz_convert('UTC').date().isoformat()
    obs=names_for(entries,OBS,start-pd.Timedelta(hours=2),end)
    changes=names_for(entries,CHANGES,start,end)
    if ({n:entries[n] for n in obs}!=prior['endpoint_observation_blob_sha1']
            or {n:entries[n] for n in changes}!=prior['raw_derived_change_blob_sha1']):
        raise ValueError('The source of observations or changes differs from the reference')
    meta={'arrival_scope':{'from_utc_date':utc(start),'through_utc_date':utc(end)},
          'evidence_hashes':{'arrival_evidence.jsonl':'exact_verified_ledger_in_memory'}}
    polls=observation_records(obs,read_blob)
    history=list(arrivals(changes,read_blob))
    print(f'採点: 観測ログ {len(polls):,} 行・初見証拠 {len(history):,} 行を照合済み',flush=True)
    price,state,_=outcome_tables(initial,future,polls,start,end,1)
    if int(price.outcome.notna().sum())!=prior['development_confirmed_prices']:
        raise ValueError('Could not reproduce the original price outcome count')
    sale=sale_tables(initial,future,polls,start,end)
    comparison=state[KEYS].merge(sale[KEYS],on=KEYS,validate='one_to_one',how='outer',indicator=True)
    if not comparison._merge.eq('both').all():
        raise ValueError('Redesigned demand cohorts must be byte-aligned')
    alt_results, buy = {},{}
    for mode in ('strict','public_show','public_event_series'):
        print(f'採点: 代替定義 {mode}',flush=True)
        alt,audit=alternatives(initial,future,polls,history,start,end,1,meta,comparison=mode)
        alt_results[mode]={'horizons':summarize(alt),'reasons':audit['reasons'],
                           'required_conditions':audit['required_conditions']}
        if mode=='strict':
            if normalize_counts(label_counts(alt))!=normalize_counts(prior['alternative_outcomes']):
                raise ValueError('Current strict counts differ from those previously published')
            buy=joint_proxy(state,alt)
    if normalize_counts(label_counts(state))!=normalize_counts(prior['demand_outcomes']):
        raise ValueError('Original demand scoring was not reproduced')
    return {'schema':'dec04_development_outcome_redesign_v1','scope':'same_archived_window_not_new_holdout',
            'origin_jst':local(start).isoformat(),'endpoint_jst':local(end).isoformat(),
            'origin_commit':commit,'endpoint_commit':endpoint,'reference_sha256':sha(REFERENCE),
            'source_receipt_sha256':digest,
            'reference_price_outcome_count_unchanged':int(price.outcome.notna().sum()),
            'state_at_horizon':summarize(state),'sale_before_show':summarize(sale),
            'alternative':alt_results,'strict_joint_buy_proxy':buy,
            'new_task_model_accuracy_scored':False,'real_purchase_outcomes_observed':False,
            'trained_or_modified_existing_models':False,'production_changes':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','isolated-git','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result=run(args.source,args.isolated_git)
    with args.output.open('x',encoding='utf-8') as stream:
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),file=stream)
    print('検証完了:',args.output)
