import unittest

import pandas as pd

from diagnose_demand_projection import compare, day3_uncertainty


class ProjectionDiagnosisTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            'origin': 'heldout', 'landmark_at': pd.Timestamp('2026-11-12'),
            'horizon_days': 3, 'ticket_id': ['A', 'B', 'C', 'D'], 'event_id': ['x','x','y','y'],
            'recipe': 'multiclass', 'true_state': [1, 0, 1, -1], 'horizon_complete': True,
            'seen_training_ticket': [False, False, True, False], 'seen_training_description': False,
            'raw_p_sold': [.6, .2, .3, .95], 'p_sold': [.2, .6, .3, .95],
            'raw_p_deleted': 0., 'p_deleted': 0.})
        self.rows['p_active'] = 1-self.rows.p_sold
        self.rows['raw_p_active'] = 1-self.rows.raw_p_sold

    def test_same_confirmed_rows_and_retains_unknown_for_top_budget(self):
        report = compare(self.rows)['multiclass']['3']['unseen_ticket_and_description']
        self.assertEqual(report['before']['sold_ap'], 1.)
        self.assertEqual(report['after']['sold_ap'], .5)
        self.assertEqual(report['before']['known'], 2)
        self.assertEqual(report['after']['top_10_percent']['selected_unknown_rows'], 1)

    def test_same_recipe_prediction_with_other_name_has_zero_delta(self):
        other = self.rows.assign(recipe='factorized_shallow')
        frame = pd.concat([self.rows, other], ignore_index=True).assign(seen_training_ticket=False)
        interval = day3_uncertainty(frame, samples=20)
        self.assertEqual(interval['events'], 2)
        self.assertGreater(interval['valid_draws'], 0)
        self.assertEqual(interval['candidate_minus_baseline_paired_event_sensitivity_95']['before'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
