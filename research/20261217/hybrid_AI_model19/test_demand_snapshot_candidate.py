import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from demand_snapshot_candidate import RECIPE,evidence_at_origin,infer,rebuild_stock
from test_demand_inventory_evidence import ORIGIN,poll


class SnapshotServingTest(unittest.TestCase):
    def sample(self,n=100):
        return pd.DataFrame({'ticket_id':[str(x) for x in range(n)],'event_id':'e',
            'landmark_at':ORIGIN,'last_observed_at':ORIGIN,'market_active_count':n,
            'price':7500.,'quantity':2.,'days_until_event':20.,'source_abstain_reason':''})

    def test_exact_membership_and_count_required(self):
        f=self.sample(2)
        exact=poll(ORIGIN,['0','1'])
        self.assertTrue(evidence_at_origin(f,[exact],ORIGIN)[0].eq('').all())
        self.assertTrue(evidence_at_origin(f,[poll(ORIGIN,['0','2'])],ORIGIN)[0]
                        .eq('source_ids_do_not_equal_complete_inventory').all())
        self.assertTrue(evidence_at_origin(f.assign(market_active_count=1),[exact],ORIGIN)[0]
                        .eq('market_stock_count_differs_from_poll').all())

    def test_new_conflict_or_staleness_never_publishes(self):
        f=self.sample(2)
        earlier=ORIGIN-pd.Timedelta(hours=1)
        raw=[poll(earlier,['0','1']),poll(ORIGIN,['0','1']),poll(ORIGIN,['0','2'])]
        self.assertTrue(evidence_at_origin(f,raw,ORIGIN)[0].eq('conflicting_latest_inventory').all())
        old=poll(ORIGIN-pd.Timedelta(hours=3),['0','1'])
        self.assertTrue(evidence_at_origin(f,[old],ORIGIN)[0].eq('no_fresh_complete_inventory').all())

    def test_known_missing_and_bad_history_are_not_overridden_by_exact_poll(self):
        f=self.sample()
        f.loc[4,'source_abstain_reason']='content_not_known_by_origin'
        known=f.index.to_series().eq(0)
        p0=np.repeat(np.array([[[.7,.2,.1]]]),4,axis=1)
        bundle=dict(recipe=RECIPE,feature_columns=['market_active_count','price'],
                    prior=p0[0],prior_weight=0.,training_support={
                        'market_active_count':[95,105],'price':[5000,10000],'quantity':[1,3],
                        'days_until_event':[10,30]})
        with patch('demand_snapshot_candidate.forecast',side_effect=lambda model,x:np.repeat(p0,len(x),axis=0)):
            p,served,report=infer(f,bundle,ORIGIN,[poll(ORIGIN,f.ticket_id)],known)
        self.assertEqual(report['served'],98)
        self.assertTrue(np.isnan(p[~served]).all())
        with self.assertRaisesRegex(ValueError,'market history'):
            infer(f,dict(bundle,feature_columns=['market_prior_sold_count']),ORIGIN,[],known)

    def test_rebuild_counts_the_id_but_not_the_quote_from_late_content(self):
        f=self.sample(3).assign(price=[1000.,5000.,9000.],market_active_count=2)
        f.loc[0,'source_abstain_reason']='content_not_known_by_origin'
        output,n=rebuild_stock(f,[poll(ORIGIN,f.ticket_id)],ORIGIN)
        self.assertEqual(n,3)
        self.assertEqual(output.market_active_count.tolist(),[3,3,3])
        self.assertEqual(output.market_price_min.tolist(),[5000.]*3)
        self.assertEqual(output.market_price_median.tolist(),[7000.]*3)
        self.assertEqual(output.market_cheaper_active_count.tolist(),[0,0,1])
        self.assertTrue(pd.isna(output.loc[0,'price_to_market_median']))
        self.assertFalse('market_price_median' in f)


if __name__=='__main__':
    unittest.main()
