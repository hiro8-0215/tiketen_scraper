import unittest

import numpy as np
import pandas as pd

from demand_controls import pair,BASE,NO_PRICE
from origin_cohort import HORIZONS


class DemandControlsTests(unittest.TestCase):
    def setUp(self):
        path=np.array([[.90,.06,.04],[.80,.12,.08],[.70,.18,.12],[.60,.24,.16]])
        self.prior=path
        self.candidate=pd.concat([pd.DataFrame({'slot':1,'event_id':'event','ticket_id':k,
              'horizon_days':HORIZONS,'served':True,'abstain_reason':'','candidate':list(path)})
              for k in ['a','b']],ignore_index=True)
        self.old=self.candidate.loc[self.candidate.ticket_id.eq('a'),['event_id','ticket_id','horizon_days']].copy()
        self.old[['p_active','p_sold','p_deleted']]=path

    def test_absent_comparator_marks_abstention_without_dropping_rows(self):
        result,audit=pair(self.candidate,self.old,self.prior,no_upstream_price=True)
        self.assertEqual((audit['source_rows'],audit['jointly_served_at_1d']),(2,1))
        self.assertEqual(result.groupby('ticket_id').served.sum().to_dict(),{'a':4,'b':0})
        first=result.loc[result.ticket_id.eq('a')]
        np.testing.assert_array_equal(np.stack(first[BASE]),self.prior)
        np.testing.assert_array_equal(np.stack(first[NO_PRICE]),np.stack(first.candidate))

    def test_no_price_ablation_cannot_be_faked(self):
        with self.assertRaisesRegex(ValueError,'separate pinned'):
            pair(self.candidate,self.old,self.prior,no_upstream_price=False)
        with self.assertRaisesRegex(ValueError,'cumulative'):
            pair(self.candidate,self.old,self.prior[::-1],no_upstream_price=True)


if __name__=='__main__':
    unittest.main()
