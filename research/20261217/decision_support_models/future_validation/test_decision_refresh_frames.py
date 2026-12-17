import unittest

import pandas as pd

from decision_refresh_frames import match_labels
from fit_first_common import HORIZONS


class ArchiveMatchTests(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp('2026-11-01 12:00')
        self.features = pd.DataFrame({
            'ticket_id': ['z', 'a'], 'event_id': ['e', 'e'],
            'landmark_at': self.start, 'price': [1000., float('nan')],
        })
        self.saved = pd.concat([
            self.features.assign(recipe='multiclass', horizon_days=h, true_state=[h % 3, -1])
            for h in HORIZONS
        ], ignore_index=True).sample(frac=1., random_state=1)

    def test_labels_aligned_even_when_keys_get_sorted(self):
        result, _ = match_labels(self.features, self.saved, 'demand', self.start,
                                  self.start + pd.Timedelta(days=7))
        self.assertEqual(result.ticket_id.tolist(), ['z', 'a'])
        self.assertEqual(result.state_5d.tolist(), [2, -1])

    def test_known_outcome_needs_a_mature_window(self):
        with self.assertRaisesRegex(ValueError, 'not mature'):
            match_labels(self.features, self.saved, 'demand', self.start,
                         self.start + pd.Timedelta(days=5))

    def test_price_and_keys_cannot_change(self):
        with self.assertRaisesRegex(ValueError, 'changed prices=1'):
            match_labels(self.features.assign(price=[999., float('nan')]), self.saved,
                         'demand', self.start, self.start + pd.Timedelta(days=7))
