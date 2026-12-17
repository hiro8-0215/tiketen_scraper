"""Conservative endpoint diagnostics: no fitting, network or invented negatives."""
import unittest
import pandas as pd
from local_csv_review import stable_demand_label, performance_times, inference_frame


class LocalCsvReviewTests(unittest.TestCase):
    def test_inference_metadata_cleanup_changes_no_columns_or_anomaly_counts(self):
        frame=pd.DataFrame({'price':[10000,20000]})
        frame.attrs={'collection_records':[{'observation':'fixture'}], 'excluded_temporal_anomalies':11,
                     'trusted_temporal_start_at':'2026-09-27'}
        before=frame.copy(); result=inference_frame(frame)
        pd.testing.assert_frame_equal(result,before)
        self.assertNotIn('collection_records',result.attrs)
        self.assertEqual(result.attrs['excluded_temporal_anomalies'],11)
        self.assertEqual(result.attrs['trusted_temporal_start_at'],'2026-09-27')

    def row(self, status, when, state, sold=None):
        return pd.Series({'status':status,'last_observed_at':pd.Timestamp(when),
                          'observation_state':state,'sold_at_source':'transition_observed',
                          'sold_at':pd.Timestamp(sold) if sold else pd.NaT})

    def test_clock_sensitive_sale_is_unknown_not_silently_shifted(self):
        later=self.row('sold','2026-11-05 06:00','sold_confirmed','2026-11-05 06:00')
        label,scope=stable_demand_label(None,later,pd.Timestamp('2026-11-04 09:49:51'),1)
        self.assertEqual((label,scope),(-1,'clock_sensitive'))

    def test_confirmed_sale_within_both_conventions_keeps_existing_label(self):
        later=self.row('sold','2026-11-04 20:00','sold_confirmed','2026-11-04 20:00')
        self.assertEqual(stable_demand_label(None,later,pd.Timestamp('2026-11-04 09:49:51'),1)[0],1)

    def test_active_after_seven_days_can_be_an_endpoint_diagnostic(self):
        later=self.row('listing','2026-11-11 14:21','active')
        self.assertEqual(stable_demand_label(None,later,pd.Timestamp('2026-11-04 09:49:51'),7)[0],0)

    def test_absence_unknown_and_missing_never_become_negative(self):
        later=self.row('listing','2026-11-11 14:21','absent_unknown')
        self.assertEqual(stable_demand_label(None,later,pd.Timestamp('2026-11-04'),1)[0],-1)
        self.assertEqual(stable_demand_label(None,None,pd.Timestamp('2026-11-04'),1)[0],-1)

    def test_explicit_proven_timezone_uses_single_existing_label(self):
        later=self.row('sold','2026-11-05 06:00','sold_confirmed','2026-11-05 06:00')
        self.assertEqual(stable_demand_label(None,later,pd.Timestamp('2026-11-04 09:49:51'),1,True)[0],1)

    def test_performance_unknown_time_matches_existing_end_of_day_rule(self):
        values=performance_times(pd.DataFrame({'perf_date':['2026-11-05','2026-11-06'], 'perf_time':['','18:30']}))
        self.assertEqual(values.iloc[0],pd.Timestamp('2026-11-05 23:59'))
        self.assertEqual(values.iloc[1],pd.Timestamp('2026-11-06 18:30'))


if __name__=='__main__':
    unittest.main()
