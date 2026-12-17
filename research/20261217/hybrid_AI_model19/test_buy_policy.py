import unittest

import numpy as np
import pandas as pd

from adoption_gate import buy_gate, WINDOWS
from buy_policy import portfolio, verify_actions, wait_bounds


PROFILE = dict(sold_miss_penalty=10000.,deleted_multiplier=.25,action_margin_yen=100.)


def fixture():
    keys = pd.DataFrame({'slot':1,'event_id':'show','ticket_id':['buy','wait','high','missing','border']})
    reference = keys.assign(candidate=[10500.,11000.,9500.,11000.,11000.],
                            frozen_model16=[9500.,11000.,9500.,11000.,10500.],served=True)
    conditional = keys.assign(retain_initial_ask=10000.,served=True)
    all_days = keys.merge(pd.DataFrame({'horizon_days':WINDOWS}),how='cross')
    d = {'buy':[.1,.8,.1],'wait':[.99,.01,0.],'high':[.1,.8,.1],
         'missing':[.1,.8,.1],'border':[.4,.5,.1]}
    a = {'buy':.01,'wait':.9,'high':.01,'missing':.01,'border':.5}
    demand = all_days.assign(candidate=all_days.ticket_id.map(d),served=True)
    alt = all_days.assign(candidate=all_days.ticket_id.map(a),served=all_days.ticket_id.ne('missing'))
    return reference,conditional,demand,alt


class ConservativeBuyTest(unittest.TestCase):
    def test_common_cohort_has_no_implicit_actions_when_abstaining(self):
        f = portfolio(*fixture(),PROFILE).query('horizon_days==1').set_index('ticket_id')
        self.assertEqual(f.candidate.to_dict(),dict(buy='buy_now',wait='wait',high='uncertain',
                                                  missing='uncertain',border='uncertain'))
        self.assertEqual(f.loc['high','abstain_reason'],'ask_exceeds_reference')
        self.assertEqual(f.loc['missing','abstain_reason'],'alternative_unavailable')
        self.assertEqual(f.loc['border','abstain_reason'],'proxy_ranges_overlap')
        self.assertFalse(f.loc['missing','served'])
        self.assertEqual(f.loc['buy','fixed_price_only'],'wait')  # Frozen Model16, not the new reference.
        self.assertEqual(set(f.always_buy),{'buy_now'})
        self.assertEqual(set(f.always_wait),{'wait'})

    def test_bounds_include_dependence_extremes(self):
        p=np.array([[.4,.4,.2],[.4,.4,.2]])
        low,high=wait_bounds(p,np.array([.3,.9]),.5,10000,.25)
        np.testing.assert_allclose(low,[3000.,2250.])
        np.testing.assert_allclose(high,[4500.,2750.])

    def test_locked_decisions_and_comparators_not_replaceable(self):
        tables=fixture()
        actions=portfolio(*tables,PROFILE)
        verify_actions(actions.sample(frac=1,random_state=0),*tables,PROFILE)
        actions.loc[0,'always_wait']='buy_now'
        with self.assertRaisesRegex(ValueError,'Sealed buy actions'):
            verify_actions(actions,*tables,PROFILE)
        with self.assertRaisesRegex(ValueError,'additional forecast keys'):
            portfolio(*tables[:3],tables[3].iloc[:-1],PROFILE)
        with self.assertRaisesRegex(ValueError,'outcome-free'):
            portfolio(*tables[:3],tables[3].assign(true_alternative=0),PROFILE)

    def test_abstention_excluded_from_paired_proxy_losses(self):
        frame=pd.concat([portfolio(*fixture(),PROFILE).assign(slot=s,true_state=1,true_alternative=0,
                      first_offer_savings=0.) for s in range(1,6)],ignore_index=True)
        r=buy_gate(frame,PROFILE)
        self.assertFalse(r['passes_on_supplied_outcomes'])
        self.assertEqual(r['horizons']['7']['abstained'],15)
        self.assertEqual(r['horizons']['7']['known'],10)
        frame['served']=True
        with self.assertRaisesRegex(ValueError,'Abstention'):
            buy_gate(frame,PROFILE)


if __name__=='__main__':
    unittest.main()
