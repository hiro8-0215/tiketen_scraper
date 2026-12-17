import unittest

import pandas as pd

from paired_outcomes import attach_outcomes


class OutcomePairingTests(unittest.TestCase):
    def setUp(self):
        self.origin='2026-12-05T02:00:00+09:00'
        self.forecast=pd.DataFrame({'slot':[1,1], 'event_id':['ev','ev'], 'ticket_id':['a','b'],
                                    'horizon_days':[3,3], 'candidate':[.25,.10], 'served':[True,True]})
        self.labels=self.forecast[['slot','event_id','ticket_id','horizon_days']].assign(
            outcome=[1,-1],observed_outcome_at=['2026-12-07T07:00:00+09:00',None])

    def test_no_negative_imputation(self):
        actual=attach_outcomes('alternative',self.forecast,self.labels,self.origin)
        self.assertEqual(actual.outcome.tolist(),[1,-1])

    def test_reject_incomplete_cohort_and_outcomes_inside_forecast_file(self):
        with self.assertRaisesRegex(ValueError,'same source keys'):
            attach_outcomes('alternative',self.forecast,self.labels.iloc[:1],self.origin)
        with self.assertRaisesRegex(ValueError,'present at forecast'):
            attach_outcomes('alternative',self.forecast.assign(outcome=[1,-1]),self.labels,self.origin)

    def test_late_outcome_cannot_be_scored(self):
        late=self.labels.copy()
        late.loc[0,'observed_outcome_at']='2026-12-08T02:00:01+09:00'
        with self.assertRaisesRegex(ValueError,'observation window'):
            attach_outcomes('alternative',self.forecast,late,self.origin)
