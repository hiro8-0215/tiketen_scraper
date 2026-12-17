import unittest

import numpy as np
import pandas as pd

from direct_buy_advantage import buy_advantage, choose_gate, historical_split


PROFILE = {'sold_miss_penalty': 7500., 'deleted_multiplier': .35}


class BuyAdvantageTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'true_state': [1, 1, 0, 2], 'true_alternative': [0, 0, 1, 1],
                                   'potential_savings': [0., 0., 40000., 5000.],
                                   'event_id': ['a', 'b', 'c', 'd']})

    def test_advantage_matches_fixed_scenario_cost(self):
        np.testing.assert_allclose(buy_advantage(self.frame, PROFILE, .5),
                                  [7500, 7500, -20000, -1187.5])
        with self.assertRaisesRegex(ValueError, 'observed'):
            buy_advantage(self.frame.assign(true_alternative=-1), PROFILE, .5)

    def test_gate_accepts_only_supported_improvement(self):
        gate, _ = choose_gate(self.frame, pd.Series([.8, .85, .65, .1]), PROFILE)
        self.assertEqual(gate, .8)
        gate, evidence = choose_gate(self.frame, pd.Series([.8, .1, .65, .1]), PROFILE)
        self.assertIsNone(gate)
        self.assertEqual(evidence['0.8']['by_scenario']['0.75']['benefit_events'], 1)

    def test_purges_earlier_group_shared_with_unknown_later_example(self):
        first, later = pd.Timestamp('2026-10-15'), pd.Timestamp('2026-10-27')
        f = self.frame.assign(origin=['source_6']*2+['source_7']*2,
                              landmark_at=[first]*2+[later]*2, ticket_id=['1', '2', '3', '4'],
                              horizon_days=7, true_state=[1, 1, 0, -1])
        context = f[['event_id', 'ticket_id', 'landmark_at']].assign(
            duplicate_group=['a', 'overlap', 'c', 'overlap'])
        train, valid, purged = historical_split(f, context, pd.Timestamp('2026-11-04'))
        self.assertEqual(purged, 1)
        self.assertEqual(train.ticket_id.tolist(), ['1'])
        self.assertEqual(valid.ticket_id.tolist(), ['3'])


if __name__ == '__main__':
    unittest.main()
