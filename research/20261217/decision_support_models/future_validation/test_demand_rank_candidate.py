"""Regression guards for chronological demand ranking experiments."""
import unittest

import numpy as np
import pandas as pd

from demand_rank_candidate import (
    RECIPES, eligible_training, factorize, logical_key, resolve_labels, select_recipe,
)
from fit_first_common import HORIZONS


class DemandRankCandidateTest(unittest.TestCase):
    def test_purge_by_group_and_ticket_and_require_strictly_mature_window(self):
        frame = pd.DataFrame({
            'ticket_id': ['a', 'b', 'c', 'd'],
            'duplicate_group': ['A', 'B', 'C', 'D'],
            'landmark_at': pd.to_datetime(['2026-10-01', '2026-10-01',
                                            '2026-10-02', '2026-10-01']),
        })
        holdout = pd.DataFrame({'ticket_id': ['a', 'some alias'],
                                'duplicate_group': ['another group', 'B']})
        result = eligible_training(frame, holdout, pd.Timestamp('2026-10-03'), 1)
        self.assertEqual(result.ticket_id.tolist(), ['d'])

    def test_canonical_keys_are_not_prefixed_again(self):
        aliases = {'e|ticket:old': 'e|created:1'}
        self.assertEqual(logical_key('e', 'old', aliases), 'e|created:1')
        self.assertEqual(logical_key('e', 'e|ticket:old', aliases), 'e|created:1')
        self.assertEqual(logical_key('e', 'e|created:1', aliases), 'e|created:1')

    def test_labels_are_recomputed_without_archived_labels(self):
        origin = pd.Timestamp('2026-10-01')
        frame = pd.DataFrame({
            'ticket_id': ['e|ticket:live', 'e|ticket:sold', 'e|ticket:missing', 'ended'],
            'event_id': ['e'] * 4, 'landmark_at': [origin] * 4,
            'state_1d': [1, 0, 0, 2],  # Deliberately wrong or unsupported.
            'performance_at': [pd.NaT, pd.NaT, pd.NaT, origin + pd.Timedelta(days=1)],
        })
        later = pd.DataFrame({
            'status': ['listing', 'sold'], 'observation_state': ['active', 'sold_confirmed'],
            'last_observed_at': pd.to_datetime(['2026-10-02 02:00', '2026-10-01 14:00'],
                                               format='mixed'),
            'sold_at': [pd.NaT, origin + pd.Timedelta(hours=14)],
            'sold_at_source': ['', 'transition_observed'],
        }, index=['e|ticket:live', 'e|ticket:sold'])
        out = resolve_labels(frame, origin + pd.Timedelta(days=2), 1, later, {}, None)
        self.assertEqual(out.tolist(), [0, 1, -1, -1])
        immature = resolve_labels(frame, origin + pd.Timedelta(days=1), 1, later, {}, None)
        self.assertEqual(immature.tolist(), [-1] * 4)

    def test_factorization_keeps_sale_probability_and_valid_mass(self):
        sold = np.array([0, .1, 1])
        risk = factorize(sold, np.array([.2, .4, .5]))
        np.testing.assert_allclose(risk[:, 1], sold)
        np.testing.assert_allclose(risk.sum(axis=1), 1)
        np.testing.assert_allclose(risk[:, 2], [.2, .36, 0])

    def test_ranking_choice_is_constrained_by_probability_loss(self):
        metrics = [(0.4, 0.1), (0.45, 0.3), (0.405, 0.2)]
        reports = {r: {str(h): {'log_loss': loss, 'sold_ap': ap} for h in HORIZONS}
                   for r, (loss, ap) in zip(RECIPES, metrics)}
        self.assertEqual(select_recipe(reports), 'factorized_shallow')


if __name__ == '__main__':
    unittest.main()
