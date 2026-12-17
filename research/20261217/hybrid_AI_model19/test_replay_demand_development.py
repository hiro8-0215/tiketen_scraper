import unittest

import pandas as pd

from replay_demand_development import evaluate


class ReplayDemandDevelopmentTest(unittest.TestCase):
    def fixtures(self):
        origin=pd.Timestamp('2026-11-27 13:04:47')
        cohort=pd.DataFrame({'event_id':['a','a','b','b','c'],'ticket_id':['1','2','3','4','5'],
                             'slot':1,'horizon_days':1})
        forecast=cohort.assign(absolute_served=[True,True,True,True,True],
                               normalized_served=[True,True,True,False,True],
                               absolute=[(.4,.3,.3)]*5,normalized=[(.2,.7,.1)]*5,prior=[(.3,.5,.2)]*5)
        observed=origin.tz_localize('Asia/Tokyo')+pd.Timedelta(hours=4)
        labels=cohort.assign(outcome=[1,-1,0,2,1],observed_outcome_at=[observed,pd.NaT,observed,observed,observed])
        overlap=cohort[['event_id','ticket_id']].assign(demand=[False,False,True,False,False])
        return forecast, labels, overlap, origin

    def test_common_rows_require_both_models_confirmed_class_and_no_overlap(self):
        result=evaluate(*self.fixtures())['1']
        self.assertEqual(result['joint_served'],4)
        self.assertEqual(result['unknown'],1)
        self.assertEqual(result['removed_known_overlap'],1)
        self.assertEqual(result['paired'],2)
        self.assertEqual(result['paired_classes'],{'0':0,'1':2,'2':0})
        self.assertIsNone(result['paired_metrics']['normalized']['sold_ap'])
        self.assertAlmostEqual(result['paired_metrics']['normalized']['brier'],.14)
        self.assertEqual(set(result['leave_one_event_out']),{'a','c'})
        self.assertEqual(result['coverage_slices']['absolute_served']['known'],3)
        self.assertEqual(result['coverage_slices']['normalized_served']['known'],2)
        self.assertEqual(result['coverage_slices']['normalized_only']['metrics'],{})

    def test_new_coverage_uses_its_own_prior_and_counts_unknown(self):
        f,y,o,at=self.fixtures()
        f.loc[0,'absolute_served']=False
        f.loc[1,'absolute_served']=False
        result=evaluate(f,y,o,at)['1']['coverage_slices']['normalized_only']
        self.assertEqual((result['known'],result['unknown']),(1,1))
        self.assertEqual(set(result['metrics']),{'normalized','prior'})
        self.assertAlmostEqual(result['metrics']['prior']['log_loss'],.69314718056)

    def test_missing_or_invalid_labels_cannot_be_silently_scored(self):
        forecasts,labels,overlap,origin=self.fixtures()
        with self.assertRaisesRegex(ValueError,'same source keys'):
            evaluate(forecasts,labels.iloc[:-1],overlap,origin)
        with self.assertRaisesRegex(ValueError,'observation window'):
            evaluate(forecasts,labels.assign(observed_outcome_at=pd.Timestamp('2026-12-01',tz='Asia/Tokyo')),
                     overlap,origin)
