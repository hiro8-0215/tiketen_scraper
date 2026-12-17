"""Audit certified Model19 alternative labels on development archives, without fitting."""
import argparse
import json
from pathlib import Path

import pandas as pd

from alternative_endpoints import from_verified_inputs
from endpoint_labels import WINDOWS, coverage_records, load_raw, local, proof
from registration import PROTOCOL, read, sha


def audited_pair(source,target,slot):
    evidence=[proof(folder) for folder in (source,target)]
    raw_start,raw_end=(load_raw(f) for f in (source,target))
    start,end=(frame.last_observed_at.max() for frame in (raw_start,raw_end))
    if pd.isna(start) or pd.isna(end) or end<=start:
        raise ValueError('Require two different verified archive clocks')
    metadata=read(evidence[1][0])
    labels,audit=from_verified_inputs(raw_start,raw_end,coverage_records([target]),target,
                                      metadata,start,end,slot,allow_partial_diagnostic=True)
    if any(sha(path)!=digest for path,digest,_ in evidence):
        raise ValueError('Archive evidence changed')
    result={str(h):{str(k):int(labels.loc[labels.horizon_days.eq(h)].outcome.eq(k).sum())
                    for k in (-1,0,1)} for h in WINDOWS}
    return {**audit,'source_jst':local(start).isoformat(),'result_jst':local(end).isoformat(),
            'source_rows':int(labels.horizon_days.eq(1).sum()),'labels':result,
            'source_commits':[commit for _,_,commit in evidence]}


def run(pairs):
    reports=[]
    for i,(source,target) in enumerate(pairs,1):
        print(f'Alternative archived origin {i}: {source.name} -> {target.name}',flush=True)
        reports.append(audited_pair(source,target,i))
    counts={str(h):{c:sum(r['labels'][str(h)][c] for r in reports) for c in ('-1','0','1')}
            for h in WINDOWS}
    per_class={str(h):{c:sum(r['labels'][str(h)][c]>0 for r in reports) for c in ('0','1')}
               for h in WINDOWS}
    minimum=read(PROTOCOL)['metrics']['alternative']['minimum_pooled_count_each_confirmed_class_per_horizon']
    return {'status':'development_archive_label_availability_only','reports':reports,'archived_row_counts':counts,
            'origins_with_class':per_class,
            'fitting_all_horizons_has_two_classes':all(v['0']>0 and v['1']>0 for v in counts.values()),
            'evaluation_reference_min_each_class_pooled_per_horizon':minimum,
            'distinctness_across_archived_origins_not_assumed':True,
            'unspecified_is_unknown':True,'training_performed':False,
            'unused_test_consumed':False,'adoption_verified':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair',type=Path,required=True,nargs=2,action='append',metavar=('SOURCE','TARGET'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=run([(s.resolve(),t.resolve()) for s,t in a.pair])
    with a.output.open('x',encoding='utf-8') as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='reports'},indent=2))
