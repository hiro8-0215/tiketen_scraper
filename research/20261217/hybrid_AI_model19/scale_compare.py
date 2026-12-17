"""Separate earlier fit, calibration and later-replay validation of market ratios."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd

from bridge_match import attach, checked_bridge
from downstream import (HORIZONS, ROOT, VALIDATION, fit_one, forecast, free_at, schema, score,
                        time_ready)
from market_scale import add_ratios, apply_mix, normalized_columns
from registration import BASELINE, read, read_registration, sha
from runtime_guard import RATIO_NUMERICS, gate, profile_training

ALPHAS = (0., .05, .10, .20, .35)
RECIPES = ('absolute', 'relative', 'relative_no_qwen')


def prior_for(frame, kind):
    from probability_paths import project_probability_paths
    prefix = 'state' if kind == 'demand' else 'alternative'
    k = 3 if kind == 'demand' else 2
    values = []
    for d in HORIZONS:
        y = frame[f'{prefix}_{d}d']
        safe = y[y>=0].to_numpy(int)
        if not len(safe):
            raise ValueError('No confirmed class proportions')
        count = np.bincount(safe, minlength=k) + 1
        values.append(count/count.sum())
    p = np.asarray(values)
    if kind == 'demand':
        return project_probability_paths(p[None,:])[0]
    return np.maximum.accumulate(p[:,1])


def validate_clock(train_end, packs, validation_start):
    if len(packs)<2 or any(not train_end < start < end < validation_start for start,end in packs):
        raise ValueError('Require at least two calibration windows saved after fit but before validation')


def learn_weight(known_predictions, prior, kind):
    results = {}
    for alpha in ALPHAS:
        losses = []
        for f,p in known_predictions:
            stats = score(f,kind,apply_mix(p,prior,alpha))
            samples = [a['log_loss'] for a in stats.values()
                       if a['known']>=40 and sum(n>0 for n in a['class_counts'].values())>=2]
            if samples:
                losses.append(float(np.mean(samples)))
        if len(losses)!=len(known_predictions):
            raise ValueError('Missing useful outcomes on a calibration origin')
        results[alpha] = losses
    base = results[0.]
    usable = [a for a,s in results.items() if all(y<=x+.005 for x,y in zip(base,s))]
    a = min(usable, key=lambda a: (np.mean(results[a]),a))
    return a, results


def run(kind, prepared, bridge, cal_paths, val_path, output):
    model_dir = ROOT/'decision_support_models'/('demand_state_model' if kind=='demand' else 'alternative_arrival_model')
    if kind=='demand':
        sys.path[:0]=[str(model_dir),str(VALIDATION)]
    else:
        sys.path[:0]=[str(model_dir),str(VALIDATION),str(ROOT/'decision_support_models/demand_state_model')]
    from snapshot_inputs import pair_identities
    from train_decision_refresh import (archived_arrays,load_pack,matured,
                                        old_feature_schema,remove_overlap)
    signature=read_registration()
    base=ROOT/BASELINE[f'{kind}_comparators']
    old_path=prepared/f'{kind}_observed.joblib'
    old_manifest=old_path.with_suffix('.manifest.json')
    if read(old_manifest)['frame_sha256']!=sha(old_path):
        raise ValueError('Training features do not match the observed archive')
    if free_at(output)<16<<20:
        raise OSError('At least 16 MiB free is required for diagnostics')
    initial=joblib.load(old_path)
    cutoff=pd.Timestamp(initial.attrs['observation_cutoff'])
    cal=[load_pack(folder,kind) for folder in cal_paths]
    val,val_meta,val_end,val_sources=load_pack(val_path,kind)
    origin=pd.Timestamp(val_meta['contract']['start_jst'])
    validate_clock(cutoff,[(pd.Timestamp(m['contract']['start_jst']),end) for _,m,end,_ in cal],origin)
    files=[base,old_path,old_manifest,bridge/'report.json',bridge/'temporal_forecasts.joblib',Path(__file__),
           *(Path(__file__).with_name(s) for s in ('runtime_guard.py','market_scale.py','downstream.py','bridge_match.py'))]
    for path in [*cal_paths,val_path]:
        files += [path/'report.json',path/'features.joblib']
    files += [model_dir/f for f in ('config.py','features.py','modeling.py')]
    guards={str(p):sha(p) for p in files}
    spec={'kind':kind,'protocol':signature['inputs']['protocol_sha256'],'inputs':guards}
    dest=output/hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    ref=checked_bridge(bridge)
    initial=matured(initial,kind,cutoff,cutoff)
    initial=time_ready(attach(initial,ref),cutoff+pd.Timedelta(seconds=1))
    val_full=add_ratios(attach(val,ref))
    ready=time_ready(val_full,origin+pd.Timedelta(seconds=1))
    cals=[add_ratios(time_ready(attach(f,ref),origin)) for f,_,_,_ in cal]
    paths=val_sources+[e for _,_,_,sources in cal for e in sources]
    mapping=pair_identities(list(dict.fromkeys(paths)))
    heldout=pd.concat([ready,*cals],ignore_index=True)
    fit_data,removed=remove_overlap(initial,heldout,mapping)
    # Both calibration origins are purged of any listing/text in the later
    # replay. All recipes use the same support and evaluation keys.
    cals=[remove_overlap(f,ready,mapping)[0] for f in cals]
    train=add_ratios(fit_data)
    n,c=old_feature_schema(joblib.load(base),kind)
    p0=prior_for(train,kind)
    original=archived_arrays(ready,val_meta,kind)
    full_metrics={k:score(ready,kind,v) for k,v in original.items()}
    measured={}
    gate_masks={}
    for recipe in RECIPES:
        nums,cats=schema(n,c,'no_qwen' if recipe.endswith('_no_qwen') else 'core_no_price')
        if recipe!='absolute':
            nums=normalized_columns(nums,train)
        started=time.perf_counter()
        candidate=fit_one(train,kind,nums,cats,4)
        runtime=time.perf_counter()-started
        # The input for calibration is out-of-fit on both time and IDs.
        calibrators=[(f,forecast(candidate,f)) for f in cals]
        alpha,grid=learn_weight(calibrators,p0,kind)
        raw=forecast(candidate,ready)
        calibrated=apply_mix(raw,p0,alpha)
        full_metrics[recipe]=score(ready,kind,raw)
        full_metrics[recipe+'_calibrated']=score(ready,kind,calibrated)
        support=profile_training(train,RATIO_NUMERICS) if recipe!='absolute' else profile_training(train)
        g=gate(val_full,support,origin)
        gate_masks[recipe]=g.serve
        measured[recipe]={'fit_seconds':runtime,'calibration_weight':alpha,'calibration_grid':grid,
                          'served':int(g.serve.sum()),'source_rows':len(val_full),
                          'hold_reasons':g.reasons.loc[~g.serve].value_counts().to_dict(),
                          'support':support}
        print(kind, recipe, 'calibration weight', alpha, 'served', int(g.serve.sum()), '/', len(val_full), flush=True)
    # Always disclose the paired error independently of operational abstention.
    both=gate_masks['absolute'] & gate_masks['relative']
    if any(sha(Path(k))!=v for k,v in guards.items()):
        raise ValueError('Inputs changed while fitting')
    output.mkdir(exist_ok=True,parents=True)
    dest.mkdir(exist_ok=False)
    out={'status':'development_only_no_promotion','contract':spec,
         'training_cutoff_jst':str(cutoff),'replay_origin_jst':str(origin),
         'calibration_known_before_replay':True,
         'fit_rows':len(train),'fit_exclusions_for_heldout_identity':removed,
         'calibration_rows':[len(f) for f in cals],'same_replay_rows':len(ready),
         'served_by_both_input_representations':int(both.sum()),
         'diagnostic_regardless_of_guard':full_metrics,'operational':measured}
    (dest/'report.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('demand','alternative'),required=True)
    for field in ('prepared','bridge','validation','output'):
        p.add_argument('--'+field,required=True,type=Path)
    p.add_argument('--calibration',action='append',required=True,type=Path)
    a=p.parse_args()
    print(run(a.kind,a.prepared.resolve(),a.bridge.resolve(),[t.resolve() for t in a.calibration],
              a.validation.resolve(),a.output.resolve()))
