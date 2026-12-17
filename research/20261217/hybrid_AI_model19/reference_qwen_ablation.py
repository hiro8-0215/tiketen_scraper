"""Paired price-feature test on archived Qwen-encoded descriptions, not adoption."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from reference_feature_ablation import (BASE, SHOW, DESIGNS, cases_and_rosters, predict,
                                        prior_rows, read_manual, scores)
from registration import read, read_registration, sha

SCHEMA='model15_semantic_v1'
# Frozen domain vocabulary, not learned from the evaluated origins.
DOMAIN={
    'semantic_seat_level':('アリーナ','スタンド','バルコニー','立見','不明'),
    'semantic_row_position':('最前','前方','中列','後方','最後列','不明'),
    'semantic_winning_route':('FC初期','復活','制作開放','一般','不明'),
    'semantic_name_status':('本人名義','他人名義','男性名義','女性名義','名義変更可','不明'),
    'semantic_identity_check':('対応可','対応不可','確認あり','確認なし','不明'),
    'semantic_distribution_type':('単独','同行','ランダム','番手選択','QR譲渡','不明'),
    'semantic_visibility':('通常','注釈','見切れ','機材開放','不明'),
}
FLAGS=('semantic_is_fc_early','semantic_is_random')
SEMANTIC_COLUMNS=tuple(f'q_{i}_{j}' for i,choices in enumerate(DOMAIN.values())
                       for j in range(len(choices)))+FLAGS
MIN_TRAIN=80
MIN_TEST=25
MIN_ORIGINS=2
LATE_QWEN_COLUMNS=BASE+SHOW+SEMANTIC_COLUMNS


def encode(entry):
    if (not isinstance(entry,dict) or entry.get('semantic_source')!='qwen15'
            or entry.get('semantic_schema_version')!=SCHEMA or entry.get('semantic_available')!=1):
        return None
    values=[]
    for key,choices in DOMAIN.items():
        value=entry.get(key)
        if not isinstance(value,str) or value not in choices:
            return None
        values.extend(int(value==choice) for choice in choices)
    flags=tuple(entry.get(key) for key in FLAGS)
    if any(type(value) not in (int,bool) or value not in (0,1) for value in flags):
        return None
    # Never use free-form "price estimate", confidence, or amounts here.
    return tuple(values)+tuple(map(int,flags))


def extract_archive(paths, receipts, text):
    if len(paths)!=len(receipts):
        raise ValueError('Supply a matching SHA256 for every local archive')
    exact=set(text)
    representations={}
    conflicts=set()
    audit=[]
    for path,digest in zip(paths,receipts):
        if sha(path)!=digest:
            raise ValueError('The Qwen archive differs from its pinned bytes')
        data=read(path)
        counts=Counter()
        for desc,value in data.items():
            if desc not in exact:
                continue
            counts['matching_exact_descriptions']+=1
            features=encode(value)
            if features is None:
                counts['wrong_schema_failed_or_incomplete']+=1
                continue
            if desc in representations and representations[desc]!=features:
                conflicts.add(desc)
            representations[desc]=features
            counts['exact_usable_descriptions']+=1
        audit.append({'archive':str(path),'sha256':digest,**dict(counts)})
    for desc in conflicts:
        representations.pop(desc,None)
    return representations,{'archives':audit,'disputed_exact_description_keys_excluded':len(conflicts),
                             'distinct_usable_exact_keys':len(representations)}


def fit(rows,cols):
    weight=1/rows.groupby('physical_id').physical_id.transform('size')
    model=LGBMRegressor(objective='regression_l1',n_estimators=180,max_depth=4,
                       num_leaves=12,min_child_samples=40,learning_rate=.035,
                       reg_lambda=5.,n_jobs=4,random_state=42,verbosity=-1)
    return model.fit(rows[list(cols)],np.log1p(rows.price),sample_weight=weight)


def attach_encoded(frame, encoded):
    base=frame.reset_index(drop=True)
    semantics=pd.DataFrame.from_dict(encoded,orient='index',columns=SEMANTIC_COLUMNS)
    by_text=base.raw_description
    ready=by_text.isin(semantics.index)
    codes=semantics.reindex(by_text).reset_index(drop=True)
    return pd.concat([base.drop(columns='raw_description'),codes],axis=1).assign(qwen_ready=ready)


def compare(samples,rosters,origins,encoded):
    cases=attach_encoded(pd.concat(samples.values(),ignore_index=True),encoded)
    methods={'rule_paired_fit':DESIGNS['show_text'],'qwen_paired_fit':BASE+SHOW+SEMANTIC_COLUMNS,
             'rule_and_qwen':DESIGNS['show_text']+SEMANTIC_COLUMNS,
             'rule_all_prior_fit':DESIGNS['show_text']}
    coverage,folds,results,models=[],[],[],{}
    for at in origins:
        train=prior_rows(cases,at,rosters[at])
        valid=cases.loc[cases.origin.eq(at)]
        common_train=train.loc[train.qwen_ready]
        x=valid.loc[valid.qwen_ready]
        usable=(len(common_train)>=MIN_TRAIN and len(x)>=MIN_TEST and x.event_id.nunique()>=2)
        coverage.append({'origin_jst':str(at),'all_prior_rows':len(train),'matched_prior_rows':len(common_train),
                         'all_confirmed_scored_population':len(valid),'matched_confirmed_rows':len(x),
                         'matched_events':int(x.event_id.nunique()),'eligible_by_coverage_only':bool(usable)})
        print(f'{at} JST: qwen train {len(common_train):,}/{len(train):,}; '
              f'valid {len(x):,}/{len(valid):,}; usable={usable}',flush=True)
        if not usable:
            continue
        pred=x[['event_id','physical_id','price','event_median_baseline']].copy()
        pred['origin']=at
        models={}
        for key,columns in methods.items():
            models[key]=fit(train if key=='rule_all_prior_fit' else common_train,columns)
            pred[key]=predict(models[key],x,columns)
        folds.append({'origin_jst':str(at),'max_paired_training_label_seen_jst':str(common_train.available_at.max()),
                      'scores':scores(pred,['event_median_baseline',*methods])})
        results.append(pred)
    if len(folds)<MIN_ORIGINS:
        return coverage,folds,None,{},methods
    return coverage,folds,pd.concat(results,ignore_index=True),models,methods


def late_cache_comparison(folder, endpoint_receipt, samples, rosters, origins, base_features, *, save=None):
    """A previous outcome-scoped text job is allowed only for this score side."""
    plan_path=folder/'description_probe_scope.json'
    receipt_path=folder/'price_semantic_report.json'
    cache=folder/'price_semantic_features.json'
    plan,receipt,endpoint=read(plan_path),read(receipt_path),read(endpoint_receipt)
    latest=origins[-1]
    if (plan['status']!='retroactive_confirmed_sale_description_probe_only'
            or plan['origin_evidence_sha256']!=endpoint['origin_receipt_sha256']
            or plan['endpoint_development_receipt_sha256']!=sha(endpoint_receipt)
            or pd.Timestamp(endpoint['observed_origin_jst']).tz_localize(None)!=latest
            or receipt['status']!='completed' or receipt['sha256']!=sha(cache)):
        raise ValueError('The diagnostic cache must be from this exact late archive pair')
    original=samples[latest]
    extra,proof=extract_archive([cache],[receipt['sha256']],set(original.raw_description))
    conflicts={k for k,v in extra.items() if k in base_features and base_features[k]!=v}
    sample_semantics={k:v for k,v in {**base_features,**extra}.items() if k not in conflicts}
    valid=attach_encoded(original,sample_semantics)
    earlier=attach_encoded(pd.concat(samples.values(),ignore_index=True),base_features)
    train=prior_rows(earlier,latest,rosters[latest])
    common_train=train.loc[train.qwen_ready]
    x=valid.loc[valid.qwen_ready]
    diagnostics={'origin_jst':str(latest),'already_known_qwen_rows_from_general_cache':
                 int(original.raw_description.isin(base_features).sum()),
                 'source_confirmed_rows_before_semantics':len(valid),'paired_rows':len(x),
                 'train_rows_from_general_cache_only':len(common_train),
                 'late_scope_sha256':sha(plan_path),'qwen_cache_receipt_sha256':sha(receipt_path),
                 'training_cache_unchanged':True,'new_qwen_generated':False,
                 'outcome_scoped_compute_not_an_operating_coverage_estimate':True,
                 'conflicts_excluded':len(conflicts),'supplement_cache':proof}
    if len(common_train)<MIN_TRAIN or len(x)<MIN_TEST or x.event_id.nunique()<2:
        return {**diagnostics,'status':'fewer_than_minimum_late_pairs'}
    latest_label=common_train.available_at.max()
    if not latest_label<latest:
        raise ValueError('Late development training requires labels known before the origin')
    pairs=x[['event_id','price','event_median_baseline']].copy()
    candidates={}
    for name,cols in {'matched_show_and_rules':DESIGNS['show_text'],
                      'matched_show_and_qwen':LATE_QWEN_COLUMNS,
                      'matched_rules_and_qwen':DESIGNS['show_text']+SEMANTIC_COLUMNS}.items():
        candidates[name]=fit(common_train,cols)
        pairs[name]=predict(candidates[name],x,cols)
    if save is not None:
        save.update(model=candidates['matched_show_and_qwen'],features=LATE_QWEN_COLUMNS,origin_jst=str(latest))
    methods=[k for k in pairs if k not in ('event_id','price')]
    return {**diagnostics,'status':'late_pair_evaluated_separately','scores':scores(pairs,methods),
            'maximum_training_label_known_jst':str(latest_label),
            'basis_source_receipt_sha256':endpoint['origin_receipt_sha256'],
            'leave_one_event_out':{k:scores(pairs.loc[pairs.event_id.ne(k)],methods)
                                   for k in sorted(pairs.event_id.unique())}}


def run(archive, endpoint, clone, previous, paths, hashes, output, *, supplemental=None):
    old=read(previous)
    if (old['status']!='nonoverlapping_development_ablation_only'
            or old['fixed_history_receipt_sha256']!=sha(archive)
            or old['fixed_terminal_receipt_sha256']!=sha(endpoint)):
        raise ValueError('Require exact source archives from the previous non-overlapping experiment')
    manual=read_manual()
    if manual[2]!=old['manual_hashes']:
        raise ValueError('As-of manual provenance changed')
    cases,rosters,provenance=cases_and_rosters(archive,endpoint,clone,manual,keep_source_text=True)
    origins=[pd.Timestamp(f['origin_jst']) for f in old['folds']]
    if any(len(cases[at])!=f['scores']['rows'] for at,f in zip(origins,old['folds'])):
        raise ValueError('The earlier reference price evaluation cohorts could not be restored')
    texts=set(pd.concat([f.raw_description for f in cases.values()],ignore_index=True))
    semantics,audit=extract_archive(paths,hashes,texts)
    coverage,folds,predicted,models,features=compare(cases,rosters,origins,semantics)
    protocol=read_registration()
    report={'status':'qwen_on_common_cached_rows_development_only' if predicted is not None else
                     'not_enough_qwen_complete_origins_to_compare',
            'archive_scope_sha256':sha(previous),'protocol_sha256':protocol['inputs']['protocol_sha256'],
            'minimum_paired_train':MIN_TRAIN,'minimum_paired_test':MIN_TEST,'minimum_origins':MIN_ORIGINS,
            'qwen_input_is_exact_source_text':True,'ownership_of_archive_scope_does_not_prove_operating_coverage':True,
            'qwen_dimensions':len(SEMANTIC_COLUMNS),'distinct_development_source_descriptions':len(texts),
            'cache':audit,'cohort_coverage':coverage,'folds':folds,
            'adoption_verified':False,'qwen_generated_this_run':False,**provenance}
    if predicted is not None:
        columns=['event_median_baseline',*features]
        report['pooled']=scores(predicted,columns)
        report['leave_one_origin_out']={str(at):scores(predicted.loc[predicted.origin.ne(at)],columns)
                                        for at in predicted.origin.unique()}
    late_weights={}
    if supplemental is not None:
        report['separate_late_description_only_diagnostic']=late_cache_comparison(
            supplemental,endpoint,cases,rosters,origins,semantics,save=late_weights)
    if any(sha(path)!=value for path,value in zip(paths,hashes)):
        raise ValueError('The read-only source Qwen archive changed during analysis')
    with TemporaryDirectory(prefix='m19_ref_qwen_',dir=output.parent) as tmp:
        stage=Path(tmp)/'output'
        stage.mkdir()
        if models:
            dest=stage/'last_development_fold_models.joblib'
            joblib.dump({'models':models,'features':features,'scope':folds[-1]['origin_jst']},dest,compress=3)
            report['last_development_weights_sha256']=sha(dest)
        if late_weights:
            dest=stage/'late_development_qwen.joblib'
            joblib.dump(late_weights,dest,compress=3)
            report['late_development_weights_sha256']=sha(dest)
        (stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        stage.rename(output)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('archive-report','endpoint-report','isolated-git','previous-report','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True,action='append')
    p.add_argument('--cache-sha256',required=True,action='append')
    p.add_argument('--supplemental-late-cache',type=Path)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    value=run(a.archive_report,a.endpoint_report,a.isolated_git,a.previous_report,a.cache,a.cache_sha256,a.output,
              supplemental=a.supplemental_late_cache)
    display={'status':value['status'],'coverage':value['cohort_coverage']}
    if 'pooled' in value:
        display['pooled']={k:v['all'] for k,v in value['pooled'].items() if isinstance(v,dict)}
    if 'separate_late_description_only_diagnostic' in value:
        later=value['separate_late_description_only_diagnostic']
        display['separate_late']={'status':later['status'],'paired_rows':later['paired_rows'],
                                'metrics':{k:v['all'] for k,v in later.get('scores',{}).items() if isinstance(v,dict)}}
    print(json.dumps(display,indent=2))
