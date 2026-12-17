import unittest

import numpy as np
import pandas as pd

from replay_first_offer import apply_scores, class_order, validate_offer_timing


class ReplayFirstOfferTest(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp('2026-11-12')
        self.end = self.start + pd.Timedelta(days=1)
        self.first = self.start + pd.Timedelta(hours=7)
        self.best = self.start + pd.Timedelta(hours=10)
        self.cohort = pd.DataFrame({
            'origin': 'heldout_november', 'landmark_at': self.start, 'event_id': 'event',
            'ticket_id': ['first', 'none', 'unknown'], 'horizon_days': 1,
            'true_state': [1, 0, 1], 'true_alternative': [1, 0, -1],
            'potential_savings': [12000., 0., 0.],
            'first_alternative_observed_at': [self.first, pd.NaT, pd.NaT],
            'best_alternative_observed_at': [self.best, pd.NaT, pd.NaT],
            'first_alternative_savings': [4000., np.nan, np.nan],
            'best_alternative_savings': [12000., np.nan, np.nan],
            'order': ['alternative_after_exit_detection', 'no_confirmed_pair', 'no_confirmed_pair']})

    def test_order_conservatively_uses_observed_bounds(self):
        t = self.first
        self.assertEqual(class_order(t, t, t), 'same_second_unknown')
        self.assertEqual(class_order(t, t-pd.Timedelta(seconds=1), pd.NaT), 'alternative_after_exit_detection')
        self.assertEqual(class_order(t, self.best, t),
                         'original_confirmed_active_at_or_after_alternative')
        self.assertEqual(class_order(t, self.best, self.start), 'alternative_inside_exit_observation_gap')

    def test_late_or_missing_first_evidence_not_usable(self):
        validate_offer_timing(self.cohort, self.start, self.end)
        for col, value in [('first_alternative_observed_at', pd.NaT),
                           ('first_alternative_savings', 13000.),
                           ('best_alternative_observed_at', self.end + pd.Timedelta(minutes=1))]:
            bad = self.cohort.copy()
            bad.loc[0, col] = value
            with self.assertRaisesRegex(ValueError, 'first/best'):
                validate_offer_timing(bad, self.start, self.end)

    def test_first_only_changes_buy_opportunity_cost_and_score_ignores_unknown(self):
        cols = ['origin', 'landmark_at', 'event_id', 'ticket_id', 'horizon_days',
                'true_state', 'true_alternative', 'potential_savings']
        actions = pd.concat([self.cohort[cols].assign(profile=profile, policy=policy, action=action)
                             for profile in ('balanced', 'safety', 'savings')
                             for policy, action in [('always_buy', 'buy_now'), ('always_wait', 'wait')]])
        report = apply_scores(self.cohort, actions)['1']
        self.assertEqual(report['aligned_rows'], 3)
        self.assertEqual(report['both_observed'], 2)
        self.assertEqual(report['became_cheaper_after_first'], 1)
        for action, first, best in [('always_buy', 1000., 3000.), ('always_wait', 1875., 1875.)]:
            score = report['scores']['balanced'][action]['0.5']
            self.assertEqual(score['first_offer']['mean_regret_yen'], first)
            self.assertEqual(score['hindsight_best']['mean_regret_yen'], best)


if __name__ == '__main__':
    unittest.main()
