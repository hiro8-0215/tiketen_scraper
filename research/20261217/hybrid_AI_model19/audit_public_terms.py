"""Read-only source-time seat and handover audit; Qwen suggestions are never labels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd

from alternative_endpoints import SEAT, marker, qualified, seat_text
from endpoint_labels import WINDOWS, canonical_frame, load_raw, proof
from holdout_endpoint_audit import fresh_active
from registration import read, sha

SEAT_FIELDS={'アリーナ':'arena','スタンド':'stand','バルコニー':'balcony','立見':'standing'}
UNKNOWN_SEAT=r'未定|不明|未確定|未発表|未表示|非公開|分かり次第|わかり次第|発券前'
CLOCKS=('state_checked_at','description_checked_at','content_checked_at')
FIELDS=('quantity','seat_tier','handover_channel','handover_timing','performance')


def load_semantics(scope, source_hash, origin):
    cache=scope/'decision_semantic_features.csv'
    receipt=read(scope/'decision_semantic_report.json')
    contract=read(scope/'scope.json')
    if (contract['status']!='source_only' or contract.get('target') is not None
            or contract['contract']['source']!=source_hash or pd.Timestamp(contract['start_jst'])!=origin
            or receipt['status']!='completed' or receipt['sha256']!=sha(cache)):
        raise ValueError('Meaning cache must have exactly this source and no target')
    columns=['text_hash','semantic_seat_level','semantic_source']
    f=pd.read_csv(cache,usecols=columns,dtype=str,keep_default_na=False)
    if f.text_hash.duplicated().any():
        raise ValueError('The Qwen cache contains ambiguous description keys')
    valid=f.semantic_source.ne('parse_error')&f.semantic_seat_level.isin(SEAT_FIELDS)
    return f.loc[valid].set_index('text_hash').semantic_seat_level.map(SEAT_FIELDS).to_dict(),receipt['sha256']


def summarize(active, origin, semantic):
    old_counts,new_counts,transitions,ready=(Counter() for _ in range(4))
    seat_status,provenance,semantics,timing=(Counter() for _ in range(4))
    subgroup={}
    for row in active.itertuples(index=False):
        f=row._asdict()
        if any(pd.notna(f.get(k)) and f[k]>origin for k in CLOCKS):
            provenance['post_origin_content_excluded']+=1
            continue
        source=f.get('description_source') or 'no_verified_source'
        provenance[source]+=1
        buckets=subgroup.setdefault(source,Counter())
        buckets['rows']+=1
        raw=f.get('seat_type')
        seat=seat_text(raw)
        if not raw:
            status='structured_field_blank'
        elif not seat:
            status='structured_field_unspecified'
        elif re.search(UNKNOWN_SEAT,seat):
            status='explicitly_not_disclosed_or_pending'
        elif marker(SEAT,seat) is not None:
            status='structured_seat_tier_recognized'
        else:
            status='structured_other_not_safely_mapped'
        seat_status[status]+=1
        old,new=(qualified(f,strict_timing=strict) for strict in (False,True))
        if new[1] is not None:
            buckets['seat_confirmed']+=1
        if new[3] is not None:
            buckets['timing_confirmed']+=1
            timing[new[3]]+=1
        for i,key in enumerate(FIELDS):
            if old[i] is not None: old_counts[key]+=1
            if new[i] is not None: new_counts[key]+=1
            if old[i] is None and new[i] is not None: transitions['gained_'+key]+=1
            if old[i] is not None and new[i] is None: transitions['removed_'+key]+=1
        text=str(f.get('raw_description') or '').strip()
        proposed=semantic.get(sha256(text.encode()).hexdigest())
        if proposed:
            result=('unverified_proposal_without_matching_literal' if new[1] is None else
                    'corroborates_existing_literal_evidence' if new[1]==proposed else
                    'disagrees_with_literal_evidence')
            semantics[result]+=1
        deadline=(row.performance_at-origin)/pd.Timedelta(days=1)
        quote=pd.to_numeric(f.get('price'),errors='coerce')
        public=(pd.notna(quote) and quote>0 and f.get('price_source')!='on_request'
                and str(f.get('is_price_on_request','')).lower() not in ('1','true'))
        if public:
            for name,values in (('old',old),('new',new)):
                if all(v is not None for v in values):
                    for h in WINDOWS:
                        if deadline>h: ready[name,h]+=1
    return dict(description_provenance=dict(provenance),structured_seat_evidence=dict(seat_status),
                matching_by_description_source={k:dict(v) for k,v in subgroup.items()},
                legacy_field_counts=dict(old_counts),strict_field_counts=dict(new_counts),
                classification_transitions=dict(transitions),strict_timing_values=dict(timing),
                qwen_seat_diagnostic_only=dict(semantics),
                ready_at_horizons={str(h):{'previous_rule':ready['old',h],'strict_rule':ready['new',h]}
                                   for h in WINDOWS})


def run(source, cache=None):
    meta,digest,commit=proof(source)
    raw=load_raw(source)
    origin=raw.last_observed_at.max()
    active=fresh_active(canonical_frame(raw),origin)
    semantics,cache_digest=load_semantics(cache,digest,origin) if cache else ({},None)
    report=summarize(active,origin,semantics)
    if sha(meta)!=digest:
        raise ValueError('Source changed during public-term audit')
    return dict(source_origin_jst=str(origin),source_rows=len(active),source_commit=commit,
                source_evidence_sha256=digest,semantic_cache_sha256=cache_digest,
                outcomes_read=False,development_inputs_audit_only=True,**report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--semantic-scope',type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    result=run(a.source,a.semantic_scope)
    with a.output.open('x',encoding='utf-8') as output:
        json.dump(result,output,indent=2,ensure_ascii=False,allow_nan=False)
        output.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))
