import unittest

import pandas as pd

from buy_aligned_candidate import align, loss_bounds_action


class BuyAlignedCandidateTest(unittest.TestCase):
    def setUp(self):
        keys = dict(origin=['source_7'], landmark_at=[pd.Timestamp('2026-10-27')],
                    ticket_id=['e|ticket:a'], event_id=['e'], horizon_days=[3])
        self.demand = pd.DataFrame({**keys, 'true_state': [-1], 'p_active': [.7],
                                    'p_sold': [.2], 'p_deleted': [.1]})
        self.alt = pd.DataFrame({**keys, 'true_alternative': [1], 'p_alternative': [.7],
                                 'potential_savings': [5000.], 'price': [20000.]})
        self.context = pd.DataFrame({**keys, 'price': [20000.], 'fair_price': [21000.],
                                     'market_price_q25': [15000.]})

    def test_alignment_preserves_unknown_in_prediction_cohort(self):
        result = align(self.demand, self.alt, self.context)
        self.assertEqual(result.true_state.tolist(), [-1])
        self.assertEqual(result.p_sold.tolist(), [.2])
        self.assertEqual(result.true_alternative.tolist(), [1])

    def test_alignment_rejects_different_day_or_price(self):
        with self.assertRaises(ValueError):
            align(self.demand, self.alt.assign(horizon_days=1), self.context)
        with self.assertRaises(ValueError):
            align(self.demand, self.alt.assign(price=21000), self.context)

    def test_fixed_policy_does_not_read_future_labels_or_savings(self):
        frame = align(self.demand, self.alt, self.context)
        profile = {'sold_miss_penalty': 7500, 'deleted_multiplier': .35}
        before = loss_bounds_action(frame, profile)
        after = loss_bounds_action(frame.assign(true_state=1, true_alternative=0,
                                                 potential_savings=0), profile)
        self.assertEqual(before.tolist(), after.tolist())

    def test_tied_zero_proxy_risks_produce_review(self):
        frame = align(self.demand, self.alt, self.context)
        profile = {'sold_miss_penalty': 7500, 'deleted_multiplier': .35}
        action = loss_bounds_action(frame.assign(p_sold=0, p_deleted=0, p_alternative=0), profile)
        self.assertEqual(action.tolist(), ['uncertain'])


if __name__ == '__main__':
    unittest.main()
