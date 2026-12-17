import unittest

import pandas as pd

from ask_anchored_price import first_confirmed_sales, predict, prior_rows


class AskAnchoredPriceTest(unittest.TestCase):
    def test_sold_price_is_first_saved_confirmed_version(self):
        a = pd.Timestamp('2026-10-01 15:00')
        b = a + pd.Timedelta(days=2)
        frame = pd.DataFrame({'logical_id': ['ticket', 'anonymous'],
            'status': ['sold', 'sold'], 'observation_state': ['sold_confirmed'] * 2,
            'sold_at_source': ['transition_observed', 'historical_unknown'],
            'sold_at': [a-pd.Timedelta(hours=2)] * 2, 'price': [11000, 19000],
            'quantity': [1, 1]})
        later = frame.assign(price=[9500, 19000])
        found = first_confirmed_sales({a: frame, b: later})
        self.assertEqual(found.logical_id.tolist(), ['ticket'])
        self.assertEqual(found.price.tolist(), [11000])
        self.assertEqual(found.available_at.tolist(), [a])

    def test_holdout_groups_and_late_labels_are_never_used_for_fit(self):
        origin = pd.Timestamp('2026-10-15')
        frame = pd.DataFrame({'logical_id': ['test_id', 'early', 'later', 'alias'],
                              'origin': [origin-pd.Timedelta(days=7)] * 4,
                              'available_at': [origin-pd.Timedelta(days=1)] * 2 + [origin, origin],
                              'duplicate_group': ['A', 'B', 'C', 'D']})
        valid = pd.DataFrame({'logical_id': ['test_id', 'not_the_alias'], 'duplicate_group': ['Z', 'D']})
        self.assertEqual(prior_rows(frame, valid, origin).logical_id.tolist(), ['early'])

    def test_asking_baseline_never_looks_at_the_label(self):
        x = pd.DataFrame({'asof_ask': [15000., 20000.], 'price': [100., 9999.]})
        self.assertEqual(predict(None, x, 'ask').tolist(), [15000., 20000.])


if __name__ == '__main__':
    unittest.main()
