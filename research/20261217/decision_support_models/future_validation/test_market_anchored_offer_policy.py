import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from market_anchored_offer_policy import fit_residual, market, predict


class MarketAnchorPolicyTest(unittest.TestCase):
    def setUp(self):
        self.prices = pd.DataFrame({
            'price': [20000., 4000., 10002000.], 'market_price_q25': [10000., 5000., 10000.],
            'p_alternative': [.8, .5, 1.], 'horizon_days': 3, 'discount_ratio': 0.,
            'p_sold': .1, 'p_deleted': .05})

    def test_market_baseline_and_local_scale(self):
        anchor, scale = market(self.prices)
        np.testing.assert_array_equal(anchor, [8000, 0, 9992000])
        np.testing.assert_array_equal(scale, [10000, 4000, 10000])

    def test_out_of_domain_does_not_extrapolate_tree(self):
        estimator = Mock()
        estimator.predict.return_value = np.asarray([2., -2.])
        anchor, adjusted, outside = predict(self.prices, {'price_domain': [2000., 380000.],
                                                         'estimator': estimator})
        np.testing.assert_array_equal(outside, [False, False, True])
        np.testing.assert_array_equal(adjusted, [20000, 0, 9992000])
        self.assertEqual(len(estimator.predict.call_args.args[0]), 2)
        self.assertEqual(anchor[-1], adjusted[-1])

    def test_fit_refuses_future_labels_and_bad_market_price(self):
        frame = self.prices.assign(origin='early', landmark_at=pd.Timestamp('2026-11-01'),
                                   event_id='event', ticket_id=['1', '2', '3'])
        with self.assertRaisesRegex(ValueError, 'mature'):
            fit_residual(frame, pd.Timestamp('2026-11-03'))
        with self.assertRaisesRegex(ValueError, 'valid source-time'):
            market(self.prices.assign(market_price_q25=0))


if __name__ == '__main__':
    unittest.main()
