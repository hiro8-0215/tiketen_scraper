import unittest

import pandas as pd

from replay_manual_metadata import compare_pairs


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            'logical_id': ['a', 'b'], 'ticket_id': ['1', '2'], 'event_id': ['e', 'f'],
            'price': [8000., 10000.], 'quantity': [1, 1], 'asof_ask': [10000., 10000.],
            'asking_price_at_origin': [10000., 10000.], 'past_event_median': [9500., 9500.],
            'model16': [9500., 8000.], 'model18': [8500., 10000.], 'model18_refined': [8000., 10000.],
        })

    def test_comparison_aligns_same_listing_and_does_not_refit(self):
        current = self.rows.assign(model16=[8500., 9000.]).iloc[::-1]
        out = compare_pairs(self.rows, current)
        self.assertEqual(out['model16']['changed_predictions'], 2)
        self.assertEqual(out['model16']['before']['mae_yen'], 1750.)
        self.assertEqual(out['model16']['after']['mae_yen'], 750.)
        self.assertEqual(out['model18']['changed_predictions'], 0)

    def test_rejects_changed_labels_and_missing_identity(self):
        with self.assertRaisesRegex(ValueError, 'Control changed'):
            compare_pairs(self.rows, self.rows.assign(price=[1., 10000.]))
        with self.assertRaisesRegex(ValueError, 'same price cohort'):
            compare_pairs(self.rows, self.rows.iloc[:1])
