"""Walk-forward Model19 price-feature comparison on already inspected archives."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unicodedata

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from origin_cohort import KEYS
from price_origin import fresh_active, known_at, public_quotes
from registration import ROOT, read, read_registration, sha
from remote_development_labels import assemble, local, pinned_endpoint
from snapshot_inputs import canonical_frame, identity_map, load_raw
from heldout_price_evaluation import basic_clean
from temporal_price import scores

HORIZON=pd.Timedelta(days=7)
VINTAGE='ef8fca5d2514d5499be21cc8e8ead6ecd6f66d2a'
BASE=('days_since_listing','days_until_event','quantity_number','desc_len','event_sold_median','event_listings')
SHOW=('show_sold_median','show_sold_count','show_listings')
TEXT_PATTERNS={
    'tier_arena':r'アリーナ', 'tier_stand':r'スタンド', 'tier_restricted':r'見切れ|制作開放|機材開放|注釈',
    'fc_early':r'FC.{0,3}(?:初期|先行)|初期当選', 'digital':r'QR(?:コード|分配|毎|ごと)|電子チケット|ログイン',
    'together':r'同行|同時入場','random':r'ランダム|番手|すり替え|番号下',
    'named':r'本人名義|女性名義|男性名義','single_sale':r'バラ売り|バラ可|単番',
    'urgency':r'急募|至急|本日中|即決',
}
MANUAL=('listed_base_price','listed_capacity','listed_fc_size','listed_stages','listed_seat_rule')
DESIGNS={'base':BASE,'plus_show':BASE+SHOW,'plus_text':BASE+tuple(TEXT_PATTERNS),
         'plus_early_manual':BASE+MANUAL,'show_text':BASE+SHOW+tuple(TEXT_PATTERNS),
         'full':BASE+SHOW+tuple(TEXT_PATTERNS)+MANUAL}
ID_COLS=['event_id','ticket_id','canonical_ticket_id','observation_state']


def read_manual():
    clock=pd.Timestamp(subprocess.check_output(
        ['git','-C',str(ROOT),'show','-s','--format=%cI',VINTAGE],text=True).strip()).tz_localize(None)
    files={k:subprocess.check_output(['git','-C',str(ROOT),'cat-file','blob',
                                    f'{VINTAGE}:手動_data/master_{k}.csv'])
           for k in ('tour','venue','artist')}
    specs={'tour':(['event_id','artist_id'],{'base_price':'listed_base_price','total_stages':'listed_stages',
                                          'seat_rule':'listed_seat_rule'}),
           'venue':(['venue'],{'capacity':'listed_capacity'}),
           'artist':(['artist_id'],{'fc_members':'listed_fc_size'})}
    tables={}
    for n,(keys,renames) in specs.items():
        part=pd.read_csv(BytesIO(files[n]),dtype=str,keep_default_na=False)[keys+list(renames)].drop_duplicates()
        if part.duplicated(keys).any() or part[keys].eq('').any().any():
            raise ValueError(f'Conflicting or blank old metadata key: {n}')
        tables[n]=(keys,part.rename(columns=renames))
    return clock,tables,{k:sha256(value).hexdigest() for k,value in files.items()}


def physical_map(frames):
    # Accept explicit public aliases only for the new experiment; no fuzzy
    # description or shared creation-time matching.
    return identity_map([frame.reindex(columns=ID_COLS,fill_value='') for frame in frames])


def exact_show(rows):
    day=pd.to_datetime(rows.perf_date,format='mixed',errors='coerce').dt.strftime('%Y-%m-%d')
    times=rows.perf_time.str.strip().str.extract(r'^([0-9]{1,2}):([0-9]{2})(?::00)?$')
    h,m=(pd.to_numeric(times[col],errors='coerce') for col in (0,1))
    venue=rows.venue.fillna('').map(lambda t:' '.join(unicodedata.normalize('NFKC',t).casefold().split()))
    # This key describes a schedule, not a ticket identity.
    key=(rows.event_id+'|'+day+'|'+times[0].str.zfill(2)+':'+times[1]+'|'+venue)
    return key.where(h.between(0,23)&m.between(0,59)&venue.ne('')&day.notna())


def source_features(frame, origin, manual):
    active=fresh_active(frame,origin)
    active=active.loc[known_at(active,origin)].copy()
    count=pd.to_numeric(active.quantity,errors='coerce')
    sold=frame.loc[frame.status.eq('sold')&frame.observation_state.eq('sold_confirmed')
                   &frame.sold_at_source.eq('transition_observed')&frame.sold_at.lt(origin)
                   &frame.last_observed_at.between(frame.sold_at,origin,inclusive='both')
                   &known_at(frame,origin)].copy()
    sold['quote']=public_quotes(sold)
    sold=sold.loc[sold.quote.notna()].copy()
    sold['show_key']=exact_show(sold)
    show=exact_show(active)
    event_med=sold.groupby('event_id').quote.median()
    at_show=sold.groupby('show_key').quote.agg(['median','size'])
    f=active[KEYS+['venue','source_file','raw_description','performance_at','logical_id']].copy()
    f['artist_id']=active.source_file.str.removesuffix('_master.csv')
    f['days_since_listing']=(origin-active.first_observed_at).dt.total_seconds()/86400
    f['days_until_event']=(active.performance_at-origin).dt.total_seconds()/86400
    f['quantity_number']=count.where(count.gt(0)&count.mod(1).eq(0))
    f['desc_len']=active.raw_description.fillna('').str.len()
    f['event_sold_median']=active.event_id.map(event_med)
    f['event_listings']=active.event_id.map(active.event_id.value_counts())
    f['event_median_baseline']=f.event_sold_median.fillna(sold.quote.median())
    f['show_sold_median']=show.map(at_show['median'])
    f['show_sold_count']=show.map(at_show['size']).fillna(0).where(show.notna())
    f['show_listings']=show.map(show.value_counts())
    raw=f.raw_description.fillna('')
    normalized=raw.map(lambda t:unicodedata.normalize('NFKC',t).casefold())
    f['text_group']=normalized.str.replace(r'\s+','',regex=True).map(
        lambda t:sha256(t.encode('utf-8')).hexdigest() if t else '')
    for key,pattern in TEXT_PATTERNS.items():
        f[key]=normalized.str.contains(pattern,regex=True).astype(float).where(normalized.ne(''))
    if manual[0]>=origin:
        raise ValueError('Manual metadata must precede every forecast source')
    for keys,table in manual[1].values():
        f=f.merge(table,on=keys,how='left',validate='many_to_one',sort=False)
    for key in MANUAL:
        f[key]=pd.to_numeric(f[key],errors='coerce')
    f['origin']=origin
    return f


def sales_snapshot(frame, at):
    good=(frame.status.eq('sold') & frame.observation_state.eq('sold_confirmed')
          & frame.sold_at_source.eq('transition_observed')&frame.sold_at.le(at)
          &frame.last_observed_at.between(frame.sold_at,at,inclusive='both')&known_at(frame,at))
    sold=frame.loc[good].copy()
    sold['price']=public_quotes(sold)
    sold['sold_quantity']=pd.to_numeric(sold.quantity,errors='coerce')
    return sold.loc[sold.price.notna(),KEYS+['price','sold_quantity','sold_at']].assign(available_at=at)


def prove_price_link(frame, snapshots):
    answer=pd.Series(False,index=frame.index,dtype=bool)
    for at,block in frame.groupby('available_at'):
        ids=snapshots[at]
        left=block.event_id+'|ticket:'+block.ticket_id
        right=block.event_id+'|ticket:'+block.sold_ticket_id
        answer.loc[block.index]=left.map(ids).fillna(left).eq(right.map(ids).fillna(right))
    return answer


def archive_plan(contract):
    files=contract['inputs']
    folders=sorted({Path(p).parent for p in files})
    for folder in folders:
        expected={Path(k) for k in files if Path(k).parent==folder}
        if folder/'snapshot_evidence.json' in expected:
            yield folder,False
        elif (folder/'identity_links.csv' in expected
              and set(folder.glob('*_master.csv'))=={p for p in expected if p.name.endswith('_master.csv')}):
            yield folder,True
        else:
            raise ValueError(f'Incomplete fixed archive: {folder.name}')


def cases_and_rosters(archive_report, checked_endpoint, clone, manual, *, keep_source_text=False):
    contract=read(archive_report)['contract']
    if any(sha(Path(p))!=d for p,d in contract['inputs'].items()):
        raise ValueError('History differs from the original verified archives')
    descriptors=list(archive_plan(contract))
    prior_endpoint=read(checked_endpoint)
    if (prior_endpoint['status']!='development_only_no_forecast_or_adoption'
            or prior_endpoint['unused_test_consumed'] is not False):
        raise ValueError('Require a designated existing development endpoint')
    fset,links,terminal={},{},[]

    def consume(raw, identity, name, *, terminal_only=False):
        canon=canonical_frame(raw,physical_map([identity]))
        at=canon.last_observed_at.max()
        if pd.isna(at) or at in links:
            raise ValueError(f'Duplicate or missing archive clock: {name}')
        if not terminal_only:
            fset[at]=source_features(canon,at,manual)
        terminal.append(sales_snapshot(canon,at))
        # Keep only identity information, not a second large copy of each archive.
        links[at]=identity.loc[identity.observation_state.eq('alias'),ID_COLS].drop_duplicates()
        print(f'{at} JST {name}: {len(fset.get(at,())):,} source rows',flush=True)
        return at

    for folder,old in descriptors:
        raw=load_raw(folder)
        ident=pd.read_csv(folder/'identity_links.csv',dtype=str,keep_default_na=False) if old else raw
        consume(raw,ident,folder.name)
    entries,reader=pinned_endpoint(prior_endpoint['endpoint_commit'],clone)
    last,proof=assemble(entries,reader)
    if proof['csv_hashes']!=prior_endpoint['endpoint_master_sha256']:
        raise ValueError('Wrong terminal snapshot bytes')
    end=consume(last,last,'development_12_04',terminal_only=True)
    if local(end).isoformat()!=prior_endpoint['verified_through_jst']:
        raise ValueError('Wrong terminal snapshot clock')
    # Later-discovered aliases can conservatively remove examples from all
    # splits. They cannot make an old sale label available before they existed.
    aliases=[]
    identity_at={}
    for at,evidence in sorted(links.items()):
        if not evidence.empty:
            aliases.append(evidence)
        identity_at[at]=physical_map([pd.concat(aliases).drop_duplicates()]) if aliases else {}
    mapping=identity_at[end]
    def resolve(frame):
        keys=frame.event_id+'|ticket:'+frame.ticket_id
        return keys.map(mapping).fillna(keys)
    sales=pd.concat(terminal,ignore_index=True)
    sales['physical_id']=resolve(sales)
    sales=sales.sort_values('available_at',kind='stable')
    conflict=sales.groupby(['physical_id','available_at'])[['sold_at','price','sold_quantity']].nunique()
    conflicted=set(conflict.loc[conflict.gt(1).any(axis=1)].index.get_level_values(0))
    sales=sales.loc[~sales.physical_id.isin(conflicted)].drop_duplicates('physical_id')
    samples,rosters={},{}
    for t,frame in sorted(fset.items()):
        if t+HORIZON>end:
            continue
        frame['physical_id']=resolve(frame)
        rosters[t]=(set(frame.physical_id),set(frame.text_group)-{''})
        visible=frame.loc[~frame.physical_id.duplicated(keep=False)]
        terminal_price=sales[['ticket_id','physical_id','price','sold_quantity','sold_at','available_at']].rename(
            columns={'ticket_id':'sold_ticket_id'})
        result=visible.merge(terminal_price,
                             on='physical_id',validate='one_to_one')
        link=prove_price_link(result,identity_at)
        okay=(result.sold_at.gt(t)&result.sold_at.le(t+HORIZON)&result.available_at.ge(result.sold_at)
              &result.performance_at.notna()&result.performance_at.gt(t)
              &result.sold_at.le(result.performance_at)&result.quantity_number.eq(result.sold_quantity)
              &result.days_since_listing.ge(0)&result.event_median_baseline.gt(0)&link)
        result=result.loc[okay].assign(status='sold',group_slug=lambda x:x.source_file.str.removesuffix('_master.csv'))
        selected=basic_clean(result)
        samples[t]=selected if keep_source_text else selected.drop(columns=['raw_description'])
    return samples,rosters,{'conflicting_terminal_physical_ids_excluded':len(conflicted),
                             'fixed_history_receipt_sha256':sha(archive_report),
                             'fixed_terminal_receipt_sha256':sha(checked_endpoint)}


def prior_rows(cases,at,roster):
    ids,text=roster
    selected=(cases.origin.le(at-HORIZON)&cases.available_at.lt(at)
              &~cases.physical_id.isin(ids)&~cases.text_group.isin(text))
    return cases.loc[selected]


def predict(model,rows,columns):
    result=np.expm1(model.booster_.predict(rows[list(columns)],num_threads=4))
    if not np.isfinite(result).all() or (result<=0).any():
        raise ValueError('Invalid price prediction')
    return result


def walk(samples,rosters):
    cases=pd.concat(samples.values(),ignore_index=True)
    folds,predictions,checks=[],[],[]
    old=None
    for at,valid in samples.items():
        train=prior_rows(cases,at,rosters[at])
        ready=len(train)>=80 and len(valid)>=25 and valid.event_id.nunique()>=2
        disjoint=old is None or old+HORIZON<=at
        checks.append({'origin_jst':str(at),'train_rows':len(train),'valid_rows':len(valid),
                       'selected':bool(ready and disjoint)})
        if not ready or not disjoint:
            continue
        weights=1/train.groupby('physical_id').physical_id.transform('size')
        pred=valid[['event_id','physical_id','price','event_median_baseline']].copy()
        pred['origin']=at
        fitted={}
        for key,columns in DESIGNS.items():
            estimator=LGBMRegressor(objective='regression_l1',n_estimators=180,max_depth=4,
                                   num_leaves=12,min_child_samples=40,learning_rate=.035,
                                   reg_lambda=5.,n_jobs=4,random_state=42,verbosity=-1)
            estimator.fit(train[list(columns)],np.log1p(train.price),sample_weight=weights)
            pred[key]=predict(estimator,valid,columns)
            fitted[key]=estimator
        scores_for_fold=scores(pred,['event_median_baseline',*DESIGNS])
        folds.append({'origin_jst':str(at),'train_rows':len(train),'maximum_label_known_jst':str(train.available_at.max()),
                      'nonmissing_score_rows':{k:int(valid[k].notna().sum()) for k in (*SHOW,*MANUAL)},
                      'scores':scores_for_fold})
        predictions.append(pred)
        old=at
        print(f'{at} JST: {len(train):,} train, {len(valid):,} paired sales',flush=True)
    if len(folds)<2:
        raise ValueError('Need multiple prior-only development windows')
    return folds,checks,pd.concat(predictions,ignore_index=True),fitted,valid


def run(archive_report, endpoint_report, clone, output):
    protocol=read_registration()
    manual=read_manual()
    samples,rosters,provenance=cases_and_rosters(archive_report,endpoint_report,clone,manual)
    folds,checked,predictions,weights,probe=walk(samples,rosters)
    with TemporaryDirectory(prefix='m19_price_ablation_',dir=output.parent) as tmp:
        stage=Path(tmp)/'candidate'
        stage.mkdir()
        file=stage/'last_development_fold_models.joblib'
        joblib.dump({'schemas':DESIGNS,'models':weights,'origin_jst':folds[-1]['origin_jst']},file,compress=3)
        reload=joblib.load(file)
        for name,cols in DESIGNS.items():
            np.testing.assert_array_equal(predict(weights[name],probe,cols),predict(reload['models'][name],probe,cols))
        scored=['event_median_baseline',*DESIGNS]
        report={'status':'nonoverlapping_development_ablation_only','folds':folds,'eligibility':checked,
                'pooled':scores(predictions,scored),'distinct_scored_physical_keys':int(predictions.physical_id.nunique()),
                'leave_one_origin_out':{str(t):scores(predictions.loc[predictions.origin.ne(t)],scored)
                                        for t in predictions.origin.unique()},
                'manual_vintage_jst':local(manual[0]).isoformat(),'manual_commit':VINTAGE,'manual_hashes':manual[2],
                'price_is_sold_state_unit_quote':True,'qwen_contribution_unmeasured':True,
                'candidate_uses_own_ask':False,'model_reload_unchanged':True,'adoption_verified':False,
                'model_sha256':sha(file),'protocol_sha256':protocol['inputs']['protocol_sha256'],**provenance}
        (stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        stage.rename(output)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive-report','endpoint-report','isolated-git','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    outcome=run(args.archive_report,args.endpoint_report,args.isolated_git,args.output)
    print(json.dumps(outcome['pooled'],indent=2))
