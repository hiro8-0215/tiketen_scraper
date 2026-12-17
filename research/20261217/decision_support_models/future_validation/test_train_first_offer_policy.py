import unittest

import numpy as np
import pandas as pd

from train_first_offer_policy import FIRST, supervised_target


class FirstOfferPolicyTest(unittest.TestCase):
    def setUp(self):
        self.earlier = pd.Timestamp('2026-10-15 23:00:00')
        self.rows = pd.DataFrame({
            'origin': 'source_6', 'landmark_at': self.earlier, 'event_id': 'e',
            'ticket_id': ['a', 'b', 'c'], 'horizon_days': 3,
            'true_state': [1, 0, -1], 'true_alternative': [1, 0, -1],
            'potential_savings': [12000., 0., 5000.], 'p_sold': [.2, .3, .1]})
        self.timing = self.rows.assign(**{FIRST: [7000., np.nan, np.nan]})

    def test_first_label_only_and_preserves_unknown(self):
        transformed = supervised_target(self.rows, self.timing.iloc[::-1])
        pd.testing.assert_frame_equal(transformed.drop(columns='potential_savings'),
                                      self.rows.drop(columns='potential_savings'))
        np.testing.assert_array_equal(transformed.potential_savings, [7000., 0., np.nan])

    def test_reject_missing_or_unproven_savings(self):
        for timing in [self.timing.loc[self.timing.ticket_id.ne('b')],
                       self.timing.assign(**{FIRST: [13000., np.nan, np.nan]}),
                       self.timing.assign(**{FIRST: [7000., np.nan, 100.]}),
                       self.timing.assign(true_alternative=[0, 0, -1])]:
            with self.assertRaisesRegex(ValueError, 'First-offer evidence'):
                supervised_target(self.rows, timing)


if __name__ == '__main__':
    unittest.main()
