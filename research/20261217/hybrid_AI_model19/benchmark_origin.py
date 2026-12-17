"""Time the real Model19 components on one verified source (never an adoption test)."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from registration import ROOT, read, sha

VALIDATION=ROOT/'decision_support_models/future_validation'
sys.path.insert(0,str(VALIDATION))


def measure(work, repeats, clock=perf_counter):
    def one():
        at=clock()
        result=work()
        return result,clock()-at
    first,first_seconds=one()
    elapsed=[]
    for _ in range(repeats):
        again,seconds=one()
        if isinstance(first,tuple):
            for a,b in zip(first,again,strict=True):
                pd.testing.assert_frame_equal(a,b,check_exact=True)
        else:
            pd.testing.assert_frame_equal(first,again,check_exact=True)
        elapsed.append(seconds)
    return first,first_seconds,elapsed


def price(source, options):
    from price_origin import forecast, matched_weights
    from snapshot_inputs import canonical_frame, identity_map, load_raw
    at=perf_counter()
    raw=load_raw(source)
    origin=raw.last_observed_at.max()
    universe=canonical_frame(raw,identity_map([raw]))
    data_seconds=perf_counter()-at
    at=perf_counter()
    reference,r=matched_weights(options.reference,'candidates.joblib')
    conditional,c=matched_weights(options.conditional,'candidate.joblib')
    weights_seconds=perf_counter()-at
    def forecast_prices():
        return forecast(universe,origin,reference,conditional)
    details={'source_read_and_canonicalize_seconds':data_seconds,'verified_weight_load_seconds':weights_seconds,
             'weights_sha256':{'reference':r['outputs']['candidates.joblib'],
                               'conditional':c['outputs']['candidate.joblib']}}
    return origin,details,forecast_prices


def demand(source, options):
    from demand_inference import predict_inputs, prepare_verified_source, source_overlap_flags
    if options.reuse_source:
        origin,frame,bundle,known,details=prepare_verified_source(
            source,options.semantics,options.weights,options.overlap,retrospective=True)
        return origin,details,lambda:predict_inputs(frame,bundle,origin,1,known=known)[0]
    from demand_source_pack import cache_details, configure, source_frame
    configure()
    from config import SEMANTIC_SCHEMA_VERSION
    from demand_overlap import load_roster
    from snapshot_inputs import load_raw
    at=perf_counter()
    raw=load_raw(source)
    origin=raw.last_observed_at.max()
    data_seconds=perf_counter()-at
    at=perf_counter()
    model=options.weights/'weights.joblib'
    record=read(options.weights/'report.json')
    model_hash=sha(model)
    if record['status']!='not_promoted' or model_hash!=record['weights_sha256']:
        raise ValueError('Need verified Model19 demand weights')
    bundle=joblib.load(model)
    registry,scope=load_roster(options.overlap,model_hash)
    weights_seconds=perf_counter()-at
    at=perf_counter()
    cache,guards=cache_details(options.semantics,origin,sha(source/'snapshot_evidence.json'),SEMANTIC_SCHEMA_VERSION)
    frame=source_frame(raw,origin,cache,bundle['feature_columns'])
    if any(sha(Path(p))!=v for p,v in guards.items()):
        raise ValueError('Semantic evidence changed during benchmark')
    feature_seconds=perf_counter()-at
    at=perf_counter()
    known,_=source_overlap_flags(frame,origin,source,registry)
    overlap_seconds=perf_counter()-at
    del raw
    def forecast_demand():
        return predict_inputs(frame,bundle,origin,1,known=known)[0]
    details={'source_read_seconds':data_seconds,'verified_weight_and_roster_load_seconds':weights_seconds,
             'source_features_with_existing_semantics_seconds':feature_seconds,
             'verified_source_reused_for_overlap':options.reuse_source,
             'overlap_computation_seconds':overlap_seconds,
             'overlap_included_repeat_source_read':not options.reuse_source,
             'demand_weights_sha256':model_hash,'fit_roster_sha256':scope['index_sha256'],
             'semantic_cache_sha256':guards[str(cache)]}
    return origin,details,forecast_demand


def alternative_input(source, options):
    from alternative_candidate import source_features
    from snapshot_inputs import canonical_frame, identity_map, load_raw
    at=perf_counter()
    raw=load_raw(source)
    origin=raw.last_observed_at.max()
    universe=canonical_frame(raw,identity_map([raw]))
    return origin,{'source_read_and_canonicalize_seconds':perf_counter()-at},partial(source_features,universe,origin)


def summarize(stage, result):
    if stage=='price':
        ref,cond=result
        if not ref[['event_id','ticket_id']].equals(cond[['event_id','ticket_id']]):
            raise ValueError('Price recipients differ')
        return len(ref),{'reference':int(ref.served.sum()),'conditional':int(cond.served.sum())}
    if stage=='demand':
        first=result.loc[result.horizon_days.eq(1)]
        return len(first),{'demand':int(first.served.sum())}
    return len(result),{'fully_known_alternative_inputs':int(result.abstain_reason.eq('').sum()),
                        'alternative_predictions':0}


def run(stage, options):
    from endpoint_labels import proof
    path,before,_=proof(options.source)
    at=perf_counter()
    origin,details,work=STAGES[stage](options.source,options)
    cold_setup=perf_counter()-at
    result,first,samples=measure(work,options.repeats)
    if sha(path)!=before:
        raise ValueError('Source manifest was modified during the benchmark')
    listings,served=summarize(stage,result)
    if listings<100:
        raise ValueError('Need at least 100 source listings for a latency diagnostic')
    p95=float(np.quantile(samples,.95))
    return {'status':'development_component_benchmark','stage':stage,'source_jst':str(origin),
            'source_evidence_sha256':before,'ledger_sha256':sha(Path(__file__)),
            'source_listings':listings,'served_or_ready':served,'warm_seconds':samples,
            'warm_p95_seconds_per_1000_input_listings':1000*p95/listings,
            'warm_p95_seconds_per_1000_served_or_ready':{k:1000*p95/v if v else None for k,v in served.items()},
            'first_run_process_local_seconds_including_setup':cold_setup+first,
            'first_call_seconds':first,'setup_detail':details,
            'host':{'logical_cpu_count':os.cpu_count(),'python':platform.python_version(),
                    'platform':platform.system()},
            'identical_results_across_trials':True,'fresh_semantic_extraction_seconds':None,
            'prediction_sha256':result_digest(result),
            'outcomes_read':False,'full_pipeline_measured':False,'adoption_verified':False}


STAGES={'price':price,'demand':demand,'alternative-inputs':alternative_input}


def result_digest(result):
    """Deterministic prediction checksum, including served masks and abstention reasons."""
    from hashlib import sha256
    tables=result if isinstance(result,tuple) else (result,)
    h=sha256()
    for frame in tables:
        serial=frame.copy()
        # pandas hashes scalar columns; stringify vector features exactly
        # rather than relying on numpy's display rounding of arrays.
        for col in serial.select_dtypes(include='object'):
            serial[col]=serial[col].map(lambda x: x.tobytes().hex() if isinstance(x,np.ndarray) else x)
        h.update(pd.util.hash_pandas_object(serial,index=True).to_numpy().tobytes())
    return h.hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='stage',required=True)
    for name,args in {'price':('reference','conditional'),'demand':('weights','overlap','semantics'),
                      'alternative-inputs':()}.items():
        q=sub.add_parser(name)
        for key in (*args,'source','output'):
            q.add_argument('--'+key,type=Path,required=True)
        q.add_argument('--repeats',type=int,choices=range(5,21),default=7,metavar='5-20')
        if name=='demand':
            q.add_argument('--reuse-source',action='store_true')
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    report=run(a.stage,a)
    with a.output.open('x',encoding='utf-8') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    print(json.dumps(report,indent=2))
