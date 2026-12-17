"""Audit fixed-volume demand screening on saved predictions; do not tune a threshold."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from audit_thesis_evaluation import DAYS, P, REFINED, ROOT, clean_states, read, sha
from audit_thesis_november import ARCHIVE, KEYS, hashes, load, matched

BUDGET_PCTS = (5, 10, 20)
ARCHIVED_AUDIT = ROOT/'output/thesis_20261206/validation_audit_v2.json'
OCT_KEYS = ['event_id','ticket_id','landmark_at','horizon_days']


def prepared(frame, keys):
    values=frame.reset_index(drop=True).sort_values(keys,kind='stable').reset_index(drop=True)
    p=values[P].to_numpy(dtype=float)
    if (values.empty or values[keys].isna().any().any() or values.duplicated(keys).any()
            or not values.true_state.isin([-1,0,1,2]).all()
            or not np.isfinite(p).all() or (p < -1e-12).any() or not np.allclose(p.sum(1),1)):
        raise ValueError('Invalid archived prediction pool')
    return values


def summary(y, selected):
    # Rank from predictions alone. Unknown rows consume the same budget as
    # labelled rows; never backfill picks with known outcomes.
    drawn=y[selected]
    captured=int((drawn==1).sum())
    labelled=int((drawn>=0).sum())
    count=int(len(drawn))
    unknown=count-labelled
    outside_unknown=int((y[~selected]==-1).sum())
    total_sold=int((y==1).sum())
    return {'notifications':count,'confirmed_sold':captured,
            'confirmed_not_sold':labelled-captured,'unknown':unknown,
            'confirmed_precision':captured/labelled if labelled else None,
            'precision_bounds_for_all_notified':[captured/count,(captured+unknown)/count] if count else None,
            'fraction_of_confirmed_sales_captured':captured/total_sold if total_sold else None,
            'recall_bounds_for_all_possible_sales':[
                captured/(total_sold+outside_unknown), (captured+unknown)/(total_sold+unknown)
            ] if total_sold else None,
            'uniform_random_expected_confirmed_sold':count*total_sold/len(y)}


def difference_bounds(y, candidate, baseline):
    # Shared notifications cancel. Only unknown outcomes in the exclusive
    # portions can change the paired number-of-sales difference.
    only_candidate=candidate & ~baseline
    only_baseline=baseline & ~candidate
    known=int(((y==1)&only_candidate).sum()-((y==1)&only_baseline).sum())
    return {'confirmed_sales_difference':known,'all_actual_sales_difference_bounds':[
        known-int(((y==-1)&only_baseline).sum()),known+int(((y==-1)&only_candidate).sum())]}


def audit(frame, keys, baseline=None):
    primary=prepared(frame,keys)
    aligned={'candidate':primary}
    if baseline is not None:
        other=prepared(baseline,keys)
        pd.testing.assert_frame_equal(other[keys+['true_state']],primary[keys+['true_state']],check_exact=True)
        aligned['baseline']=other
    y=primary.true_state.to_numpy(int)
    result={'pool':len(y),'confirmed':int((y>=0).sum()),'confirmed_sales':int((y==1).sum()),
            'unknown':int((y==-1).sum()),'argmax':{},'budgets':{}}
    # Stable ordering after sorting by keys; labels play no role in ties.
    scores={name: np.argsort(-f.p_sold.to_numpy(), kind='stable') for name,f in aligned.items()}
    for name,f in aligned.items():
        result['argmax'][name]=summary(y,f[P].to_numpy().argmax(1)==1)
    limits={str(pct): max(1,len(y)*pct//100) for pct in BUDGET_PCTS}
    limits['equal_to_candidate_argmax']=result['argmax']['candidate']['notifications']
    for name,count in limits.items():
        selected={}
        for recipe,order in scores.items():
            pick=np.zeros(len(y),dtype=bool)
            pick[order[:count]]=True
            selected[recipe]=pick
        point={recipe:summary(y,pick) for recipe,pick in selected.items()}
        point['candidate_minus_argmax_same_budget']=(difference_bounds(
            y,selected['candidate'],primary[P].to_numpy().argmax(1)==1)
            if name=='equal_to_candidate_argmax' else None)
        if 'baseline' in selected:
            point['candidate_minus_baseline']=difference_bounds(y,selected['candidate'],selected['baseline'])
        result['budgets'][name]=point
    return result


def run(output):
    october=REFINED/'candidate_predictions.csv'
    check=read(ARCHIVED_AUDIT)
    october_input={october:check['inputs_sha256'][str(october.relative_to(ROOT))]}
    hashes(october_input)
    octo=clean_states(october,(0,1,2),'true_state')
    cmp,contract,inputs,times=load()
    nov=joblib.load(ARCHIVE/'demand_holdout_predictions.joblib')
    recipe=contract['components']['demand']
    if not all(pd.api.types.is_bool_dtype(nov[k]) for k in ('seen_training_ticket','seen_training_description')):
        raise ValueError('Expected explicit overlap flags')
    nov=nov[~(nov.seen_training_ticket|nov.seen_training_description)]
    rows={'october_existing_archive':{},'november_predeadline_archive':{}}
    for h in DAYS:
        q=octo[octo.horizon_days.eq(h)]
        reference=check['demand_refined'][str(h)]
        if q.true_state.ge(0).sum()!=reference['rows'] or q.true_state.eq(-1).sum()!=reference['unknown']:
            raise ValueError('October archive cohort differs')
        rows['october_existing_archive'][str(h)]=audit(q,OCT_KEYS)
        v=nov[nov.horizon_days.eq(h)]
        baseline,candidate=(v[v.recipe.eq(recipe[k])] for k in ('baseline','candidate'))
        matched(baseline,candidate,'true_state')
        if not baseline.horizon_complete.all():
            raise ValueError('Forecast outcome window not mature')
        rows['november_predeadline_archive'][str(h)]=audit(candidate,KEYS,baseline)
    hashes(october_input|inputs)
    result={'scope':'retrospective_fixed_notification_budget_not_an_adoption_test',
            'october_model':'calibrated_refinement_saved_on_full_cohort',
            'october_original_compared':False,'october_original_reason':'unlabelled_rows_not_saved',
            'november_models':{k:recipe[k] for k in ('baseline','candidate')},'november_jst':cmp['jst'],
            'november_demand_sealed_hours_after_origin':times['demand'],'budget_pct':list(BUDGET_PCTS),
            'unknown_does_not_mean_no_sale':True,'measured_notification_outcomes':False,
            'production_modified':False,'new_training':False,
            'input_sha256':{str(k.relative_to(ROOT)):v for k,v in (october_input|inputs).items()},
            'results':rows}
    with output.open('x',encoding='utf-8') as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    for origin,report in run(args.output).items():
        summary3=report['3']
        print(origin,summary3['pool'],summary3['budgets']['10'],flush=True)
