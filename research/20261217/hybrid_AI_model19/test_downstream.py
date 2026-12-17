import unittest

import numpy as np
import pandas as pd

from bridge_match import FEATURES
from downstream import calibration, pool_alt, schema, score


class DownstreamTests(unittest.TestCase):
    def test_ablation_removes_all_legacy_fair_price_fields(self):
        nums = ['price', 'fair_price', 'price_to_fair', 'fair_discount_pct',
                'market_active_count', 'price_to_market_median', 'base_price', 'semantic_is_fc_early']
        cats = ['event_id', 'semantic_seat_level']
        core, _ = schema(nums, cats, 'core_no_price')
        price, _ = schema(nums, cats, 'crossfit_price')
        self.assertEqual(set(price)-set(core), set(FEATURES))
        self.assertEqual(core, ['price','market_active_count','price_to_market_median','semantic_is_fc_early'])
        self.assertEqual(schema(nums, cats, 'no_qwen')[1], ['event_id'])
        self.assertEqual(schema(nums, cats, 'no_market')[0], ['price','semantic_is_fc_early'])
        self.assertIn('base_price', schema(nums, cats, 'manual_replay')[0])

    def test_unknown_is_not_relabelled(self):
        f = pd.DataFrame({'event_id': ['a','b','b'],
                          **{f'alternative_{d}d': [1,0,-1] for d in (1,3,5,7)}})
        p = np.tile([[.9],[.1],[1.]], (1,4))
        out = score(f,'alternative',p)['7']
        self.assertEqual(out['known'], 2)
        self.assertEqual(out['unknown'], 1)
        self.assertAlmostEqual(out['brier'], .01)
        names = [f'alternative_{d}d' for d in (1,3,5,7)]
        self.assertEqual(len(pool_alt(f, ['event_id'], names)), 8)

    def test_reliability_keeps_exact_one(self):
        x = calibration(np.array([0,1]), np.array([[1.,0.],[0.,1.]]), 1)
        self.assertEqual(x['ece'], 0.)
        self.assertEqual(x['bins'][-1]['bin'], 9)
