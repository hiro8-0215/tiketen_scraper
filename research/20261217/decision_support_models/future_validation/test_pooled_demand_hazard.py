import unittest

import numpy as np
import pandas as pd

from pooled_demand_hazard import cumulative, interval_training


class PooledDemandHazardTest(unittest.TestCase):
    def setUp(self):
        # Confirmed exits in each horizon, plus an unobserved earlier endpoint.
        self.rows = pd.DataFrame({
            'id': range(10),
            'state_1d': [1, 2, 0, 0, 0, 0, 0, 0, 0, -1],
            'state_3d': [1, 2, 1, 2, 0, 0, 0, 0, 0, 1],
            'state_5d': [1, 2, 1, 2, 1, 2, 0, 0, 0, 1],
            'state_7d': [1, 2, 1, 2, 1, 2, 1, 2, 0, 1],
        })

    def test_no_unknown_is_promoted_to_active_risk_set(self):
        x, audit = interval_training(self.rows, ['id'])
        self.assertFalse(x.id.eq(9).any())
        self.assertEqual(audit['3']['end_known_but_prior_unknown'], 1)
        self.assertEqual(list(x.loc[x.id.eq(0), 'interval_end_day']), [1])
        self.assertEqual(audit['7']['classes'], {'0': 1, '1': 1, '2': 1})

    def test_confirmed_exit_cannot_reverse_or_change_cause(self):
        self.rows.loc[0, 'state_5d'] = 2
        with self.assertRaisesRegex(ValueError, 'reverses'):
            interval_training(self.rows, ['id'])

    def test_compose_paths_without_postprocessing_labels(self):
        q = np.tile([.75,.2,.05], (1,4,1))
        p = cumulative(q)
        np.testing.assert_allclose(p.sum(-1), 1)
        np.testing.assert_allclose(p[0,1], [.5625,.35,.0875])
        self.assertTrue((np.diff(p[0,:,0]) <= 0).all())
        self.assertTrue((np.diff(p[0,:,1:], axis=0) >= 0).all())
        with self.assertRaisesRegex(ValueError, 'Invalid conditional'):
            cumulative(q*2)


if __name__ == '__main__':
    unittest.main()
