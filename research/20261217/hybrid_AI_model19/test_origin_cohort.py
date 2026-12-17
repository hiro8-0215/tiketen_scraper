import unittest
import pandas as pd
from origin_cohort import align, HORIZONS


class OriginCohortTests(unittest.TestCase):
    def setUp(self):
        self.source=pd.DataFrame({'event_id':['e','e'],'ticket_id':['a','b']})
        self.predict=pd.DataFrame({'event_id':'e','ticket_id':'a','horizon_days':HORIZONS,'candidate':.3})

    def test_comparators_preserve_unserved_source(self):
        rows=align(self.source,self.predict,['candidate'],horizons=True)
        self.assertEqual(len(rows),8)
        self.assertEqual(rows.groupby('ticket_id').candidate.count().to_dict(),{'a':4,'b':0})

    def test_future_fields_and_unregistered_ids_are_rejected(self):
        cases=(self.predict.assign(true_state=0),
               self.predict.assign(ticket_id='elsewhere'), self.predict.iloc[:-1],
               self.predict.assign(ticket_id='e|ticket:a'))
        for data in cases:
            with self.subTest(shape=data.shape):
                with self.assertRaises(ValueError):
                    align(self.source,data,['candidate'],horizons=True)

    def test_price_uses_one_row_per_listing(self):
        data=self.predict.iloc[[0]].drop(columns='horizon_days').assign(candidate=12345)
        result=align(self.source,data,['candidate']).set_index('ticket_id')
        self.assertEqual(result.loc['a','candidate'],12345)
        self.assertTrue(pd.isna(result.loc['b','candidate']))
