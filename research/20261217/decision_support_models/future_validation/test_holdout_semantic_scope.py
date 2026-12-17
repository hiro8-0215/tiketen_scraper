import unittest

import pandas as pd

from holdout_semantic_scope import decision_scope, target_price_cases


class HoldoutSemanticScopeTest(unittest.TestCase):
    def test_price_scope_only_uses_buyer_version_of_description_and_quantity(self):
        t = pd.Timestamp('2026-11-12 16:30')
        active = pd.DataFrame({'logical_id': ['valid', 'anon'], 'price': [15000, 18000],
                               'quantity': [2, 1], 'raw_description': ['source text', 'anon']})
        target = pd.DataFrame({'logical_id': ['valid', 'anon'], 'price': [9000, 5000],
                               'quantity': [1, 1], 'raw_description': ['outcome text', 'other'],
                               'status': ['sold', 'sold'], 'observation_state': ['sold_confirmed'] * 2,
                               'sold_at_source': ['transition_observed', 'historical_unknown'],
                               'sold_at': [t+pd.Timedelta(hours=2)] * 2})
        selected = target_price_cases(active, target, t, t+pd.Timedelta(days=7))
        self.assertEqual(selected.logical_id.tolist(), ['valid'])
        self.assertEqual(selected.raw_description.tolist(), ['source text'])
        self.assertEqual(selected.quantity.tolist(), [2])
        self.assertEqual(selected.observed_sold_quantity.tolist(), [1])
        self.assertEqual(selected.price.tolist(), [15000])
        self.assertEqual(selected.observed_sold_price.tolist(), [9000])

    def test_decision_scope_cannot_expand_beyond_active_events_or_horizon(self):
        t = pd.Timestamp('2026-11-12 16:30')
        active = pd.DataFrame({'logical_id': ['already listed'], 'event_id': ['e']})
        target = pd.DataFrame({'logical_id': ['already listed', 'new', 'wrong event', 'too late'],
                               'event_id': ['e', 'e', 'other', 'e'],
                               'first_observed_at': t + pd.to_timedelta([1, 1, 1, 4], unit='d')})
        self.assertEqual(decision_scope(active, active, target, t, 3).logical_id.tolist(), ['new'])


if __name__ == '__main__':
    unittest.main()
