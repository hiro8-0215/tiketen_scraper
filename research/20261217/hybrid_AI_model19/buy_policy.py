"""Conservative first-offer proxy decision. No probability independence or purchase claim."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from adoption_gate import KEYS, WINDOWS
from alternative_endpoints import MIN_FRACTION, MIN_YEN
from evidence_chain import store
from origin_cohort import validate
from registration import PROTOCOL, read, sha

ACTION_KEYS = KEYS + ['horizon_days']
ACTION_COLUMNS = ['served','candidate','always_wait','always_buy','fixed_price_only',
                  'abstain_reason']


def profile_values(profile):
    values = tuple(profile[k] for k in ('sold_miss_penalty','deleted_multiplier','action_margin_yen'))
    if (not all(type(x) in (int,float) for x in values) or not np.isfinite(values).all()
            or values[0] <= 0 or not 0 <= values[1] <= 1 or values[2] < 0):
        raise ValueError('Require a finite, predeclared missed-offer penalty, deletion weight and decision margin')
    return values


def wait_bounds(probs, offered, success, penalty, deletion):
    active, sold, deleted = probs.T
    # With only the marginal events, maximize overlap with loss by assigning
    # replacement offers to sold cases first, then deleted cases. The opposite
    # ordering minimizes overlap. No product-of-probabilities assumption.
    largest = np.minimum(sold, offered) + deletion * np.minimum(deleted, np.maximum(offered-sold,0))
    smallest = np.maximum(offered-active-deleted,0) + deletion * np.minimum(
        deleted,np.maximum(offered-active,0))
    initial = sold + deletion*deleted
    return np.maximum(0.,penalty*(initial-success*largest)), penalty*(initial-success*smallest)


def portfolio(reference, conditional, demand, alternative, profile, *, protocol=None):
    m = (protocol or read(PROTOCOL))['metrics']['buy_if_enabled']
    penalty, deletion, margin = profile_values(profile)
    keys = reference[KEYS].copy()
    if keys.empty:
        raise ValueError('Require the full source cohort')
    forecast = keys.merge(pd.DataFrame({'horizon_days':WINDOWS}),how='cross')
    specs = [(reference,KEYS,{'candidate':'reference','frozen_model16':'model16','served':'reference_served'}),
             (conditional,KEYS,{'retain_initial_ask':'ask','served':'conditional_served'}),
             (demand,ACTION_KEYS,{'candidate':'demand','served':'demand_served'}),
             (alternative,ACTION_KEYS,{'candidate':'alternative','served':'alternative_served'})]
    for table, join_keys, cols in specs:
        validate(table,join_keys)
        if (any(c.startswith(('outcome','true_','future_','observed_outcome')) for c in table)
                or not pd.api.types.is_bool_dtype(table.served) or table.served.isna().any()):
            raise ValueError('Buy policy inputs must be outcome-free forecasts with a boolean served flag')
        forecast = forecast.merge(table[join_keys+list(cols)].rename(columns=cols),how='outer',
                                  on=join_keys,validate='one_to_one' if join_keys==ACTION_KEYS else 'many_to_one',
                                  indicator=True)
        if not forecast._merge.eq('both').all():
            raise ValueError('Missing or additional forecast keys in the common source cohort')
        forecast = forecast.drop(columns='_merge')
    ask, reference, incumbent = (pd.to_numeric(forecast[k],errors='coerce').to_numpy(float)
                                 for k in ('ask','reference','model16'))
    valid_prices = np.isfinite([ask,reference,incumbent]).all(axis=0)&(ask>0)&(reference>0)&(incumbent>0)
    price_ok = valid_prices&forecast.reference_served&forecast.conditional_served
    alternative_ok = forecast.alternative_served.to_numpy()
    demand_ok = forecast.demand_served.to_numpy()
    reasons = np.select([~alternative_ok,~demand_ok,~price_ok],
                        ['alternative_unavailable','demand_unavailable','reference_or_ask_unavailable'],default='')
    result = forecast[ACTION_KEYS].copy()
    result['always_wait']='wait'
    result['always_buy']='buy_now'
    result['fixed_price_only']=np.select([~(np.isfinite(ask)&np.isfinite(incumbent)&(ask>0)&(incumbent>0)),
                                           ask<=incumbent],['uncertain','buy_now'],default='wait')
    actions = np.full(len(result),'uncertain',dtype=object)
    valid = reasons==''
    if valid.any():
        demand_values = np.stack(forecast.loc[valid,'demand']).astype(float)
        offer = forecast.loc[valid,'alternative'].to_numpy(float)
        alt_values = np.column_stack([1.-offer,offer])
        for values, columns in ((demand_values,3),(alt_values,2)):
            if (values.ndim!=2 or values.shape[1]!=columns or not np.isfinite(values).all()
                    or (values<0).any() or (values>1).any()
                    or not np.allclose(values.sum(axis=1),1.,rtol=0,atol=1e-8)):
                raise ValueError('Invalid served upstream probability vector')
        price = ask[valid]
        minimum_savings = np.maximum(MIN_YEN,price*MIN_FRACTION)
        possible = price > minimum_savings
        buy_wins = possible | (offer == 0)
        wait_wins = buy_wins.copy()
        for success in m['replacement_success_assumptions']:
            # The actual first-offer price is not predicted. Its savings lie in
            # [the minimum meaningful saving, ask] whenever there is a hit.
            low_buy = success*offer*minimum_savings
            high_buy = success*offer*price
            low_wait,high_wait = wait_bounds(demand_values,offer,success,penalty,deletion)
            buy_wins &= high_buy+margin < low_wait
            wait_wins &= high_wait+margin < low_buy
        affordable = price<=reference[valid]
        actions[valid] = np.select([buy_wins&affordable,wait_wins],['buy_now','wait'],default='uncertain')
        valid_reasons = np.select([~possible&(offer>0),buy_wins&~affordable,actions[valid]=='uncertain'],
                                  ['positive_offer_below_price_floor','ask_exceeds_reference',
                                   'proxy_ranges_overlap'],default='')
        reasons = reasons.astype(object)
        reasons[valid]=valid_reasons
    result['candidate']=actions
    result['served']=result.candidate.ne('uncertain')
    result['abstain_reason']=reasons
    return result[ACTION_KEYS+ACTION_COLUMNS]


def verify_actions(stored, reference, conditional, demand, alternative, profile):
    # Verify sealed decisions from the same inputs, before reading independ-
    # ent outcome evidence. Neither a prediction nor a comparator can be tuned
    # while evaluating it.
    expect=portfolio(reference,conditional,demand,alternative,profile).sort_values(ACTION_KEYS)
    kept=stored[ACTION_KEYS+ACTION_COLUMNS].sort_values(ACTION_KEYS)
    if not kept.reset_index(drop=True).equals(expect.reset_index(drop=True)):
        raise ValueError('Sealed buy actions differ from the locked outcome-free decision recipe')


def smoke(bundle, output):
    receipt = read(bundle/'report.json')
    if receipt['status']!='partial_development_bundle_not_sealable' or receipt['outcome_paths']!=[]:
        raise ValueError('The diagnostic requires a partial source-only bundle, not outcomes')
    files = {role:bundle/(role+'.joblib') for role in
             ('reference_price','conditional_sale_price','demand','alternative')}
    if {p.name:sha(p) for p in files.values()}!=receipt['output_sha256']:
        raise ValueError('Source forecast bytes changed')
    # Test-only profile to exercise availability, not a production preference.
    profile=dict(sold_miss_penalty=10000.,deleted_multiplier=.25,action_margin_yen=100.)
    decisions=portfolio(*(joblib.load(path) for path in files.values()),profile)
    report = {'status':'development_abstention_diagnostic_only','source_jst':receipt['source_jst'],
              'source_bundle_sha256':sha(bundle/'report.json'),'tested_profile_not_selected':profile,
              'decision_code_sha256':sha(Path(__file__)),
              'listings':int(decisions.horizon_days.eq(1).sum()),'decision_keys':len(decisions),
              'decisions_per_horizon':{str(h):part.candidate.value_counts().to_dict()
                  for h,part in decisions.groupby('horizon_days')},
              'abstain_reasons':decisions.loc[~decisions.served,'abstain_reason'].value_counts().to_dict(),
              'outcomes_read':False,'proxy_losses_scored':False,'adoption_verified':False}
    store(output,report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    options=parser.parse_args()
    print(smoke(options.bundle, options.output))
