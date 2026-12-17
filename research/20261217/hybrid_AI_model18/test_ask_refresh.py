import unittest

import numpy as np
import pandas as pd

from ask_refresh import RECIPES, fit, pick, predict, prior_rows


class TestAskRefresh(unittest.TestCase):
    def test_training_purges_reused_ids_text_and_immature_origins(self):
        frame = pd.DataFrame({
            'logical_id': ['a', 'b', 'c', 'd', 'e'],
            'duplicate_group': ['g', 'h', 'i', 'j', 'k'],
            'origin': pd.to_datetime(['2026-11-10']*4+['2026-11-16']),
            'available_at': pd.to_datetime(['2026-11-18']*3+['2026-11-20', '2026-11-18']),
        })
        valid = pd.DataFrame({'logical_id': ['a', 'x'], 'duplicate_group': ['z', 'h']})
        selected = prior_rows(frame, valid, pd.Timestamp('2026-11-20'))
        self.assertEqual(selected.logical_id.tolist(), ['c'])

    def test_repeated_validation_win_required(self):
        def report(values):
            return {'scores': {k: {'mae_yen': v} for k, v in zip(RECIPES, values)}}
        latest = [report([1000, 1000, 1010, 500]), report([1000, 1000, 1010, 1100]),
                  report([1000, 1000, 1010, 1100])]
        self.assertEqual(pick(latest), 'asking_price')
        self.assertEqual(pick(latest + [report([1000, 1000, 1010, 800])]), 'residual_manual')

    def test_raw_ask_and_fitted_median_are_different_purposes(self):
        data = pd.DataFrame({'asof_ask': [10000., 12000., 20000.], 'price': [10000., 10000., 18000.]})
        np.testing.assert_array_equal(predict(fit(data, 'asking_price'), data), data.asof_ask)
        np.testing.assert_array_equal(predict(fit(data, 'shrunk_median'), data), [9000., 11000., 19000.])


if __name__ == '__main__':
    unittest.main()
