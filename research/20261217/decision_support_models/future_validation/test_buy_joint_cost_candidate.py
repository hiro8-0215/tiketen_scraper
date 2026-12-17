import unittest

import numpy as np
import pandas as pd

from buy_joint_cost_candidate import expected_costs, features, fit, infer, policy

PROFILE = {'sold_miss_penalty': 7500., 'deleted_multiplier': .35}


class BuyJointCostTest(unittest.TestCase):
    def setUp(self):
        n = 360
        labels = np.arange(n) % 6
        self.frame = pd.DataFrame({
            'origin': 'previous', 'landmark_at': pd.Timestamp('2026-10-15'), 'event_id': 'event',
            'ticket_id': np.arange(n).astype(str), 'horizon_days': 1,
            'price': np.arange(n) * 100. + 10000., 'market_price_q25': 5000.,
            'discount_ratio': 0.1, 'p_sold': .25, 'p_deleted': .12, 'p_alternative': .7,
            'true_state': labels // 2, 'true_alternative': labels % 2,
            'potential_savings': np.where(labels % 2, 3000., 0.)})

    def test_joint_cost_distinguishes_equal_marginals(self):
        # Both have 50% sale and 50% alternative, but not the same joint risk.
        both = np.array([[.5, 0., 0., .5, 0., 0.], [0., .5, .5, 0., 0., 0.]])
        buy, wait = expected_costs(both, [2000., 2000.], PROFILE, .5)
        np.testing.assert_allclose(buy, [1000., 1000.])
        np.testing.assert_allclose(wait, [1875., 3750.])

    def test_training_rejects_immature_or_invalid_rows(self):
        with self.assertRaisesRegex(ValueError, 'matured'):
            fit(self.frame, pd.Timestamp('2026-10-15 23:59'))
        bad_savings = self.frame.assign(potential_savings=900.)
        with self.assertRaisesRegex(ValueError, 'savings'):
            fit(bad_savings, pd.Timestamp('2026-10-17'))

    def test_unknown_rows_excluded_and_decisions_do_not_use_labels(self):
        unknown = self.frame.iloc[[0]].assign(ticket_id='unknown', true_state=-1,
                                              true_alternative=-1, potential_savings=np.nan)
        frame = pd.concat([self.frame, unknown], ignore_index=True)
        bundle = fit(frame, pd.Timestamp('2026-10-17'))
        self.assertEqual(bundle['training_rows'], 360)
        self.assertEqual(bundle['supported_days'], [1])
        data = frame.iloc[:5]
        feature_only = data.drop(columns=['true_state', 'true_alternative', 'potential_savings'])
        pd.testing.assert_frame_equal(features(data), features(feature_only))
        p, s = infer(feature_only, bundle)
        np.testing.assert_allclose(p.sum(1), 1.)
        np.testing.assert_array_equal(policy(data, bundle, PROFILE, p, s),
                                      policy(feature_only, bundle, PROFILE, p, s))
        self.assertEqual(policy(feature_only.assign(horizon_days=7), bundle, PROFILE, p, s).tolist(),
                         ['wait'] * 5)


if __name__ == '__main__':
    unittest.main()
