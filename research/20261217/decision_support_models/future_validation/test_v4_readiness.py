import unittest
import pandas as pd
from worker import policy_evidence_supported
from prepare_retraining import physical_cohorts


class ReadinessTests(unittest.TestCase):
    def test_positive_only_or_immature_policy_score_not_published(self):
        f=pd.DataFrame({'true_state':[0,1,2], 'true_alternative':[0,1,1],
                        'horizon_complete':[True,True,True]})
        self.assertTrue(policy_evidence_supported(f))
        self.assertFalse(policy_evidence_supported(f.assign(true_alternative=1)))
        self.assertFalse(policy_evidence_supported(f.assign(horizon_complete=False)))
        self.assertFalse(policy_evidence_supported(f.drop(columns='horizon_complete')))
        self.assertFalse(policy_evidence_supported(f.assign(true_state=0)))

    def test_rotated_code_and_repeated_text_stay_in_one_cv_group(self):
        f=pd.DataFrame({'event_id':['e']*3,'ticket_id':['old','new','different'],
            'duplicate_group':['text1','text2','text2'],
            'landmark_at':pd.to_datetime(['2026-09-27','2026-09-28','2026-09-29']),
            'price':[100,200,300]})
        before=f.copy()
        ids={'e|ticket:old':'physical1','e|ticket:new':'physical1','e|ticket:different':'physical2'}
        result=physical_cohorts(f,ids)
        self.assertEqual(result.duplicate_group.nunique(),1)
        self.assertEqual(result.ticket_id.tolist(),['physical1','physical1','physical2'])
        pd.testing.assert_series_equal(result.price,f.price)
        pd.testing.assert_frame_equal(f,before)
        with self.assertRaisesRegex(ValueError,'Repeated source'):
            physical_cohorts(pd.concat([f,f]),ids)


if __name__=='__main__':unittest.main()
