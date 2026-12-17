import unittest

import numpy as np
import pandas as pd

from runtime_guard import gate, profile_training


class RuntimeGuardTests(unittest.TestCase):
    def setUp(self):
        self.at = pd.Timestamp('2026-12-03 12:00')
        self.frame = pd.DataFrame({'ticket_id': np.arange(150), 'event_id': 'event',
                                   'landmark_at': self.at, 'last_observed_at': self.at,
                                   'price': 5000., 'quantity': 2., 'days_until_event': 3.,
                                   'market_active_count': 100.})
        self.support = profile_training(self.frame)

    def test_respects_boundaries_and_missing_values(self):
        f = self.frame.copy()
        f.loc[0, 'last_observed_at'] = self.at-pd.Timedelta(hours=2)
        f.loc[1, 'last_observed_at'] = self.at-pd.Timedelta(hours=2,seconds=1)
        f.loc[2, 'price'] = np.nan
        f.loc[3, 'last_observed_at'] = self.at+pd.Timedelta(seconds=1)
        self.assertEqual(gate(f, self.support, self.at).reasons.iloc[:4].tolist(),
                         ['', 'stale_or_unverified_source', 'missing_critical_input',
                          'stale_or_unverified_source'])

    def test_shift_abstains_even_when_all_values_present(self):
        f = self.frame.assign(price=50000.)
        result = gate(f, self.support, self.at)
        self.assertTrue(result.reasons.eq('distribution_shift').all())
        self.assertEqual(result.shift['price']['outside_training_range'], 1.)

    def test_low_count_and_absent_upstream_features(self):
        result = gate(self.frame.iloc[:40], self.support, self.at)
        self.assertTrue(result.reasons.eq('insufficient_rows_for_shift_check').all())
        with self.assertRaisesRegex(ValueError, 'schema'):
            gate(self.frame, self.support, self.at, price_bridge_required=True)

    def test_unsupported_event_does_not_mask_supported_event(self):
        f = self.frame.copy()
        f.loc[:49, ['event_id','market_active_count']] = ['new', 1000.]
        result = gate(f,self.support,self.at)
        self.assertEqual(int(result.serve.sum()), 100)
        self.assertTrue(result.reasons.iloc[:50].eq('distribution_shift').all())
