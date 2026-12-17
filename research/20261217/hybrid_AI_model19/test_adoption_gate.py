import unittest

import numpy as np
import pandas as pd

from adoption_gate import buy_gate, check_paths, operating_checks, price_gate, probability_gate


class AcceptanceTests(unittest.TestCase):
    def test_confirmed_price_cohort_positive_and_missing_support(self):
        rows=[]
        for s in range(1,6):
            for i in range(70):
                y=4000. if i%2 else 60000.
                rows.append((s,f'e{i%12}',str(i),True,y,y+1000.,y+900.,y+1200.,y+100.))
        f=pd.DataFrame(rows,columns=['slot','event_id','ticket_id','served','outcome','frozen_model16',
                                     'frozen_model18','prior_event_median','candidate'])
        yes=price_gate(f,'reference_price')
        self.assertTrue(yes['passes_on_supplied_outcomes'],yes['failed_checks'])
        self.assertFalse(yes['production_promotion'])
        f.loc[f.outcome.eq(4000.),'outcome']=np.nan
        self.assertIn('low_price_support',price_gate(f,'reference_price')['failed_checks'])

    def test_probability_acceptance_keeps_paths_and_pairs(self):
        rows=[]
        for s in range(1,6):
            for i in range(180):
                y=i%3
                old=np.eye(3)[y]*.6+.4/3
                new=np.eye(3)[y]*.85+.15/3
                for day in (1,3,5,7):rows.append((s,f'e{i%12}',str(i),day,True,y,new,old,np.ones(3)/3,old))
        frame=pd.DataFrame(rows,columns=['slot','event_id','ticket_id','horizon_days','served',
            'outcome','candidate','archived_multiclass_recipe','fixed_training_prior','matching_candidate_without_price'])
        r=probability_gate(frame,'demand')
        self.assertTrue(r['passes_on_supplied_outcomes'],r['failed_checks'])
        frame.at[1,'candidate']=np.array([.01,.98,.01])
        with self.assertRaisesRegex(ValueError,'Cumulative'):
            probability_gate(frame,'demand')

    def test_buy_wait_tie_is_not_a_gain(self):
        rows=[(s,'e',str(i),h,True,1,i%2,i%2*1000,'wait','wait','buy_now','wait')
              for s in range(1,6) for i in range(20) for h in (1,3,5,7)]
        f=pd.DataFrame(rows,columns=['slot','event_id','ticket_id','horizon_days','served','true_state',
            'true_alternative','first_offer_savings','candidate','always_wait','always_buy','fixed_price_only'])
        r=buy_gate(f,dict(sold_miss_penalty=1000,deleted_multiplier=.2))
        self.assertFalse(r['passes_on_supplied_outcomes'])
        self.assertTrue(r['proxy_not_actual_purchases'])

    def test_alternative_can_abstain_after_show_but_not_resume(self):
        f=pd.DataFrame({'slot':1,'event_id':'e','ticket_id':'T','horizon_days':[1,3,5,7],
                        'served':[True,True,False,False],
                        'p':[.1,.4,np.nan,np.nan]})
        check_paths(f,['p'],2,allow_prefix=True)
        with self.assertRaisesRegex(ValueError,'partly served'):
            check_paths(f,['p'],2)
        f.loc[3,'served']=True
        with self.assertRaisesRegex(ValueError,'cannot resume'):
            check_paths(f,['p'],2,allow_prefix=True)
        f.loc[3,'served']=False
        f.at[1,'p']=.05
        with self.assertRaisesRegex(ValueError,'decreases'):
            check_paths(f,['p'],2,allow_prefix=True)

    def test_serving_warm_latency_has_independent_check(self):
        f=pd.DataFrame({'slot':range(1,6),'warm_seconds':.2,'cached_listings':1000,
                        'semantic_seconds':5.0,'cold_seconds':1.0})
        self.assertTrue(operating_checks(f)['passes_on_supplied_outcomes'])
        f.loc[1,'warm_seconds']=9.
        self.assertFalse(operating_checks(f)['passes_on_supplied_outcomes'])
