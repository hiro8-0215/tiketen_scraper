"""Evaluate immutable original price controls on source-time inputs."""
import hashlib
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from origin_cohort import KEYS, align
from price_origin import fresh_active,known_at
from registration import BASELINE, ROOT, read, read_registration, sha

# price_origin adds the existing Model18 and validation import roots.
import heldout_price_evaluation as legacy
from config import MIN_PRICE


def legacy_id_key(value):
    if value.startswith('created:') and '|' in value:
        event,created=value.removeprefix('created:').split('|',1)
        return f'{event}|created:{created}'
    return value if '|ticket:' in value or '|created:' in value or value.startswith('ticket:') else 'ticket:'+value


def frozen_controls(*, include_registries=False):
    pinned=read_registration()['inputs']['baseline_sha256']
    model16=legacy.reference('current')
    if model16['hashes']['model16.joblib']!=pinned['model16_weights']:
        raise ValueError('Reference is not the thesis baseline')
    model18=joblib.load(ROOT/BASELINE['model18_weights'])
    if model18['reference_hashes']!=model16['hashes']:
        raise ValueError('Model18 reference receipt differs from the thesis baseline')
    features=legacy.BASE/'features.joblib'
    digest=read(legacy.REFINEMENT/'report.json')['contract']['hashes'][features.name]
    if sha(features)!=digest:
        raise ValueError('Cannot verify Model18 training duplicate groups')
    trained=joblib.load(features)[0]
    fold_path=ROOT/'hybrid_AI_model15/artifacts/folds.csv'
    folds=pd.read_csv(fold_path,dtype={'ticket_id':str})
    oof=pd.read_csv(ROOT/BASELINE['model16_oof'],dtype={'ticket_id':str})
    comparable=['ticket_id','fold']
    if not folds[comparable].equals(oof[comparable]) or folds.duplicate_group.isna().any():
        raise ValueError('Model16 duplicate groups do not match the frozen OOF IDs and folds')
    train_groups=set(trained.duplicate_group)|set(model18['train_groups'])|set(folds.duplicate_group)
    ids=set(model16['population'].ticket_id)|set(model16['population'].logical_ticket_id)
    bundles=(model16['payload'],model18,ids,train_groups)
    if not include_registries:
        return bundles
    roster={'frozen_model16':{'id_keys':sorted({legacy_id_key(v) for v in ids}),
                              'text_hashes':sorted(set(folds.duplicate_group))},
            'frozen_model18':{'id_keys':sorted({legacy_id_key(v) for v in
                                             set(model18['train_ids'])|set(trained.logical_id)}),
                              'text_hashes':sorted(set(trained.duplicate_group)|set(model18['train_groups']))}}
    inputs=[features,legacy.REFINEMENT/'report.json',fold_path,
            *(ROOT/BASELINE[n] for n in ('model16_population','model16_oof','model16_weights','model18_weights'))]
    cutoff={'frozen_model16':model16['report']['training_cutoff'],
            'frozen_model18':max(pd.Timestamp(model18['cutoff']),trained.label_observed_at.max()).isoformat()}
    return *bundles,roster,inputs,cutoff


def reference_cohort(universe, ids, origin, controls):
    """Source-only filters shared by inference and bounded description planning."""
    _,m18,ref_ids,groups=controls
    active=fresh_active(universe,origin)
    # Probe the legacy static filters using an arbitrary constant price. The
    # actual asking quote is never copied into either control's feature frame.
    rows=active.assign(group_slug=active.source_file.str.removesuffix('_master.csv'))
    rows=rows.loc[known_at(rows,origin)]
    good=legacy.basic_clean(rows.assign(status='sold',price=MIN_PRICE)).index
    rows=rows.loc[good].copy()
    rows['perf_date']=pd.to_datetime(rows.perf_date,errors='coerce')
    normalized=rows.raw_description.fillna('').str.replace(r'\s+','',regex=True).str.lower()
    rows['_evaluation_text_group']=normalized.map(lambda t:hashlib.sha1(t.encode()).hexdigest())
    visited=legacy.training_overlap(rows,ids,set(m18['train_ids']),ref_ids,groups)
    return active, rows.loc[~visited].copy(), {
        'excluded_by_legacy_static_rules':int(len(active)-len(rows)),
        'known_model16_or_18_id_or_text':int(visited.sum())}


def source_controls(universe, ids, origin, cache_path, cache_digest, manuals, *, controls=None):
    """Retain null predictions where comparable inputs or unseen status fail."""
    if sha(cache_path)!=cache_digest:
        raise ValueError('Price semantic cache does not match the verified receipt')
    cache=read(cache_path)
    controls=controls if controls is not None else frozen_controls()
    m16,m18,*_=controls
    for model in (m16,m18):
        if any(name=='price' or 'asof_ask' in name or 'ask_to_' in name for name in
               (*model['numeric'],*model['categorical'])):
            raise ValueError('Reference controls cannot consume their own asking price')
    active,rows,diagnostic=reference_cohort(universe,ids,origin,controls)
    semantic=rows.raw_description.map(lambda t:bool(cache.get(t,{}).get('semantic_available')))
    x=rows.loc[semantic].assign(price=np.nan,prediction_at=origin)
    num_controls=['frozen_model16','frozen_model18']
    predicted=pd.DataFrame(columns=KEYS+num_controls)
    if not x.empty:
        sold=universe.status.eq('sold')&universe.observation_state.eq('sold_confirmed')
        sold &= universe.sold_at_source.eq('transition_observed')&universe.sold_at.lt(origin)
        sold &= universe.last_observed_at.between(universe.sold_at,origin,inclusive='left')
        sold &= known_at(universe,origin)
        history=universe.assign(prediction_at=universe.first_observed_at,
                    group_slug=universe.source_file.str.removesuffix('_master.csv'),
                    timestamp_valid=sold,label_observed_at=universe.last_observed_at.where(sold))
        with patch.object(legacy.legacy_loader,'SEMANTIC_FEATURES_FILE',cache_path), \
                patch.object(legacy.legacy_loader,'_master',lambda name:pd.read_csv(manuals[name])):
            x=legacy.features(x,history)
        if set(x.logical_id)!=set(rows.loc[semantic,'logical_id']):
            raise ValueError('Control feature building changed the listing sample')
        predicted=x[KEYS].assign(frozen_model16=legacy.predict(m16,x),frozen_model18=legacy.predict(m18,x))
    if sha(cache_path)!=cache_digest:
        raise ValueError('Reference cache changed during scoring')
    return align(active,predicted,num_controls), {
        **diagnostic,'absent_semantics_among_unseen':int((~semantic).sum())}


def manual_controls():
    from frozen_candidate_round import MANUAL
    expected=read(legacy.BASE/'spec.json')['input_manifest']
    return legacy.manual_inputs(expected,MANUAL)
