import unittest

import numpy as np
import pandas as pd

from fit_first_common import HORIZONS
from train_buy_refresh import bootstrap_delta
from train_decision_refresh import matured, remove_overlap, score_forecasts


class DecisionRefreshTests(unittest.TestCase):
    def test_cutoff_applies_to_saved_availability_and_each_horizon(self):
        t = pd.Timestamp('2026-11-01')
        rows = pd.DataFrame({'landmark_at': [t], **{f'state_{h}d': [1] for h in HORIZONS}})
        self.assertTrue(matured(rows, 'demand', t+pd.Timedelta(days=4),
                                t+pd.Timedelta(days=5)).empty)
        latest = matured(rows, 'demand', t+pd.Timedelta(days=4), t+pd.Timedelta(days=4))
        self.assertEqual(latest[[f'state_{h}d' for h in HORIZONS]].iloc[0].tolist(), [1, 1, -1, -1])

    def test_aliases_and_text_are_purged(self):
        past = pd.DataFrame({'ticket_id': list('abcd'), 'event_id': ['ev']*4,
                             'duplicate_group': list('ijkl'), 'semantic_text_hash': list('pqrs')})
        valid = pd.DataFrame({'ticket_id': list('xyz'), 'event_id': ['ev']*3,
                              'duplicate_group': list('jan'), 'semantic_text_hash': list('ras')[:2] + ['m']})
        remaining, count = remove_overlap(past, valid, {'ev|ticket:x': 'ev|ticket:a'})
        self.assertEqual(remaining.ticket_id.tolist(), ['d'])
        self.assertEqual(count, 3)

    def test_report_excludes_unknown_not_negative(self):
        f = pd.DataFrame({'ticket_id': ['a', 'b', 'c'], 'event_id': ['x', 'y', 'z'],
                          'landmark_at': pd.Timestamp('2026-11-20'), 'price': 4000,
                          **{f'alternative_{h}d': [0, 1, -1] for h in HORIZONS},
                          **{f'potential_savings_{h}d': [0., 2000., np.nan] for h in HORIZONS}})
        stats, all_rows = score_forecasts(f, {'test': np.tile([[.2], [.7], [.9]], (1,4))}, 'alternative')
        self.assertEqual(len(all_rows), 12)
        self.assertEqual(stats['test']['1']['class_counts'], {'0': 1, '1': 1})
        self.assertEqual(stats['test']['1']['unknown'], 1)
        self.assertAlmostEqual(stats['test']['1']['brier'], .065)

    def test_paired_bootstrap_requires_several_events(self):
        self.assertIsNone(bootstrap_delta(pd.DataFrame({'event_id': ['a','a']}), [-1,1]))
        self.assertEqual(bootstrap_delta(pd.DataFrame({'event_id': ['a','b','b']}), [0,0,0]), [0.,0.])
