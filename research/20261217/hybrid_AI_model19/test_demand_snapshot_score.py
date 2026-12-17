import unittest

import numpy as np
import pandas as pd

from demand_snapshot_score import forecast_table,summarize


class SnapshotRepairScoringTest(unittest.TestCase):
    def test_newly_provided_counts_unknown_and_excludes_archived_overlap(self):
        sites=pd.DataFrame({'event_id':'e','ticket_id':list('abcde')})
        before=np.array([False,False,True,False,False])
        after=np.array([True,True,True,False,True])
        prior=np.repeat(np.array([[.45,.45,.10]]),4,axis=0)
        candidate=np.repeat(np.array([[[.25,.65,.10]]]),20,axis=0).reshape(5,4,3)
        candidate[~after]=np.nan
        rows=forecast_table(sites,before,after,candidate,prior)
        rows['archived_multiclass']=[np.array([.65,.25,.10])]*len(rows)
        rows['archived_available']=True
        rows['outcome']=rows.ticket_id.map(dict(a=1,b=-1,c=0,d=1,e=1))
        rows['demand']=rows.ticket_id.eq('e')
        report=summarize(rows)['1']['newly_provided']
        self.assertEqual(report['source_rows'],3)
        self.assertEqual(report['known_before_pairing'],2)
        self.assertEqual(report['unknown'],1)
        self.assertEqual(report['known_with_archived_but_overlap'],1)
        self.assertEqual(report['paired_classes'],{'0':0,'1':1,'2':0})
        self.assertEqual(report['paired_rows'],1)
        self.assertIsNone(report['metrics']['candidate']['sold_ap'])
        self.assertLess(report['metrics']['candidate']['log_loss'],
                        report['metrics']['archived_multiclass']['log_loss'])
        self.assertEqual(summarize(rows)['1']['both_abstained']['paired_rows'],0)


if __name__=='__main__':
    unittest.main()
