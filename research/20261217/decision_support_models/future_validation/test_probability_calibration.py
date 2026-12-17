import unittest
import numpy as np
import pandas as pd
from probability_calibration import fit_calibration,apply_calibration,choose_positive_alert,alert_metrics
from strict_summary import compare


class CalibrationTests(unittest.TestCase):
    def test_class_bias_can_repair_prior_without_mutating_model_predictions(self):
        p=np.tile([.9,.05,.05],(300,1)); saved=p.copy()
        y=np.repeat([0,1,2],100)
        fit=fit_calibration(y,p)
        out=apply_calibration(p,fit)
        self.assertLess(abs(out[:,1].mean()-1/3),abs(p[:,1].mean()-1/3))
        np.testing.assert_array_equal(p,saved)
        np.testing.assert_allclose(out.sum(1),1)

    def test_missing_class_is_not_fitted(self):
        with self.assertRaises(ValueError):
            fit_calibration([0,1],np.array([[.8,.1,.1],[.1,.8,.1]]))
        with self.assertRaises(ValueError):
            apply_calibration([[.8,.8]], {'temperature':1.,'class_bias':[0.,0.]})

    def test_threshold_is_chosen_before_test_metrics(self):
        chosen=choose_positive_alert([0,0,1,1],[.1,.2,.4,.5])
        self.assertEqual(chosen['status'],'selected_on_tune_only')
        threshold=chosen['threshold']
        a=alert_metrics([0,1],[.3,.6],threshold)
        b=alert_metrics([1,0],[.3,.6],threshold)
        self.assertEqual(chosen['threshold'],threshold)
        self.assertNotEqual(a,b)

    def test_purged_three_dates_are_needed_and_supported(self):
        rows=[]
        for day in ['2026-10-01','2026-10-10','2026-10-20']:
            for i in range(150):
                y=i%3
                rows.append({'ticket_id':day+str(i),'landmark_at':pd.Timestamp(day),
                             'true_state':y,'p_active':.8 if y==0 else .1,
                             'p_sold':.8 if y==1 else .1,'p_deleted':.8 if y==2 else .1})
        f=pd.DataFrame(rows)
        result=compare(f,'demand',7)
        self.assertEqual(result['status'],'compared_not_promoted')
        self.assertEqual(result['test_rows'],150)
        self.assertEqual(compare(f[f.landmark_at.lt('2026-10-20')],'demand',7)['status'],'insufficient_evidence')
        f['ticket_id'] = f.groupby('landmark_at').cumcount().astype(str)
        self.assertEqual(compare(f,'demand',7)['status'], 'insufficient_evidence')
