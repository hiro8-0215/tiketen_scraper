import unittest

import pandas as pd

from fit_first_common import HORIZONS
from freeze_holdout_decision_models import horizon_counts


class FreezeHoldoutDecisionModelsTest(unittest.TestCase):
    def test_future_labels_cannot_enter_freeze(self):
        t = pd.Timestamp('2026-11-01')
        frame = pd.DataFrame({'landmark_at': [t] * 4,
                              **{f'state_{h}d': [-1, 0, 1, 2] for h in HORIZONS}})
        with self.assertRaisesRegex(ValueError, 'after the certified training cutoff'):
            horizon_counts(frame, 'demand', t+pd.Timedelta(days=6))
        result = horizon_counts(frame, 'demand', t+pd.Timedelta(days=7))
        self.assertEqual(result['7'], {'0': 1, '1': 1, '2': 1})

    def test_missing_confirmed_negative_is_not_a_class(self):
        t = pd.Timestamp('2026-11-01')
        frame = pd.DataFrame({'landmark_at': [t] * 2,
                              **{f'alternative_{h}d': [-1, 1] for h in HORIZONS}})
        with self.assertRaisesRegex(ValueError, 'confirmed classes'):
            horizon_counts(frame, 'alternative', t+pd.Timedelta(days=7))


if __name__ == '__main__':
    unittest.main()
