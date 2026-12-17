import copy
import unittest
from plot_improvement_results import validate_reports


class PlotReportTests(unittest.TestCase):
    def fixture(self):
        score={'accuracy':.8,'log_loss':.5,'brier_mean_columns':.1,'class_counts':{'0':8,'1':2}}
        section={'labelled_rows':10,'unknown_rows':5,'prediction_rows':15,'metrics':score}
        report={'models':{k:{'horizons':{'1':copy.deepcopy(section)}} for k in ['demand','alternative']}}
        comparison={'original_report_preserved':True,'legacy_reconstruction_max_error':1e-16,
            'nonmonotonic_ticket_paths':{'after':{'p_sold':0,'p_deleted':0}},
            'horizons':{'1':{'labelled_rows':10,'before':copy.deepcopy(score),'after':copy.deepcopy(score)}}}
        manifest={'status':'completed','evaluation_purpose':'posthoc_diagnostic_not_independent_test',
                  'evaluation_horizons_days':[1]}
        return manifest,comparison,report,copy.deepcopy(report)

    def test_consistent_saved_reports_are_accepted_without_mutation(self):
        args=self.fixture();before=copy.deepcopy(args)
        self.assertEqual(validate_reports(*args),[1])
        self.assertEqual(args,before)

    def test_incomplete_or_misrepresented_evaluation_is_rejected(self):
        for field,value in [('status','running'),('evaluation_purpose','independent_test')]:
            args=self.fixture();args[0][field]=value
            with self.assertRaises(ValueError):validate_reports(*args)

    def test_changed_scores_cohorts_or_counts_are_rejected(self):
        args=self.fixture();args[2]['models']['demand']['horizons']['1']['metrics']['log_loss']=.6
        with self.assertRaisesRegex(ValueError,'report mismatch'):validate_reports(*args)
        args=self.fixture();args[2]['models']['alternative']['horizons']['1']['unknown_rows']=6
        with self.assertRaisesRegex(ValueError,'counts'):validate_reports(*args)
        args=self.fixture();args[1]['horizons']['1']['labelled_rows']=11
        with self.assertRaisesRegex(ValueError,'populations'):validate_reports(*args)

    def test_unfixed_paths_or_legacy_reconstruction_mismatch_are_rejected(self):
        args=self.fixture();args[1]['nonmonotonic_ticket_paths']['after']['p_sold']=1
        with self.assertRaisesRegex(ValueError,'monotonicity'):validate_reports(*args)
        args=self.fixture();args[1]['legacy_reconstruction_max_error']=.1
        with self.assertRaisesRegex(ValueError,'reconstruction'):validate_reports(*args)
