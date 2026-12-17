import unittest

import pandas as pd

from alternative_endpoints import COMPARISON_TERMS, group_arrivals, public_first
from evaluation_redesign_1204 import sale_by_deadline

ORIGIN=pd.Timestamp('2026-11-27 13:04:47')
DEADLINE=ORIGIN+pd.Timedelta(days=7)
SHOW=ORIGIN+pd.Timedelta(days=2)


class RedesignTests(unittest.TestCase):
    def test_sale_before_an_early_show_is_observable_and_sale_after_is_not_assumed(self):
        no_poll=lambda _:None
        day=pd.Timedelta(days=1)
        self.assertEqual(sale_by_deadline(SHOW,DEADLINE,ORIGIN,1,SHOW-day,no_poll)[0],1)
        self.assertEqual(sale_by_deadline(SHOW,DEADLINE,ORIGIN,1,SHOW+day,no_poll)[0],-1)
        self.assertEqual(sale_by_deadline(SHOW,DEADLINE,ORIGIN,1,SHOW,no_poll)[0],-1)
        self.assertEqual(sale_by_deadline(SHOW,DEADLINE,ORIGIN,-1,pd.NaT,no_poll)[0],-1)

    def test_known_withdrawal_or_active_at_cutoff_is_not_a_verified_sale(self):
        self.assertEqual(sale_by_deadline(SHOW,DEADLINE,ORIGIN,2,ORIGIN+pd.Timedelta(hours=1),
                                         lambda _:None)[0],0)
        self.assertEqual(sale_by_deadline(SHOW,DEADLINE,ORIGIN,1,DEADLINE,
                                         lambda t:t+pd.Timedelta(minutes=1))[0],0)
        self.assertEqual(sale_by_deadline(pd.NaT,DEADLINE,ORIGIN,1,DEADLINE,
                                         lambda t:t)[0],-1)

    def test_public_show_does_not_promote_unknown_or_different_performance_to_a_match(self):
        a=('2026-12-05','17:00','hall')
        b=('2026-12-06','17:00','hall')
        at=lambda h:ORIGIN+pd.Timedelta(hours=h)
        data=[(at(1),(2,None,None,None,b),6000.,False),
              (at(2),(2,None,None,None,None),7000.,False),
              (at(3),(2,None,None,None,a),8000.,True),
              (at(4),(2,None,None,None,a),10000.,False),
              (at(4),(2,None,None,None,a),9000.,False),
              (at(5),(2,None,None,None,a),1000.,False)]
        hit,unknown,_=public_first(group_arrivals(data,COMPARISON_TERMS['public_show']),(2,a),10000.)
        self.assertEqual(hit,(at(4),9000.))
        self.assertEqual(unknown,at(2))
        hit,unknown,_=public_first(group_arrivals(data,COMPARISON_TERMS['public_event_series']),(2,),10000.)
        self.assertEqual(hit,(at(1),6000.))
        self.assertEqual(unknown,at(3))

    def test_later_known_price_does_not_turn_first_unpriced_or_ambiguous_cheap_into_a_negative(self):
        at=lambda h:ORIGIN+pd.Timedelta(hours=h)
        grouping=group_arrivals([(at(1),(3,),1000.,False),(at(2),(2,),None,False),
                                 (at(3),(2,),float('inf'),False),(at(4),(2,),50000.,True)],(0,))
        hit,unknown,_=public_first(grouping,(2,),10000.)
        self.assertIsNone(hit)
        self.assertEqual(unknown,at(2))


if __name__=='__main__':
    unittest.main()
