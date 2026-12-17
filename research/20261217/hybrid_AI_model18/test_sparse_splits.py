import unittest
import pandas as pd
from experiments import forward_splits


def population():
    # Many sold-first-only times between sparsely observed listing transitions.
    dates = pd.date_range('2026-01-01', periods=400, freq='h')
    return pd.DataFrame({
        'prediction_at': dates,
        'label_observed_at': dates + pd.Timedelta(minutes=1),
        'logical_id': [f'id{i}' for i in range(400)],
        'duplicate_group': [f'text{i}' for i in range(400)],
        'price': 10000., 'event_id': 'e',
        'seen_listing': [(i < 40 or i >= 320) for i in range(400)],
    })


class SparseSplitTests(unittest.TestCase):
    def test_only_eligible_time_blocks_define_validation_windows(self):
        frame = population()
        folds = forward_splits(frame, min_train=10, min_valid=20)
        self.assertEqual(len(folds), 3)
        for _, train, valid in folds:
            self.assertTrue(frame.loc[valid, 'seen_listing'].all())
            self.assertGreaterEqual(len(valid), 20)
            self.assertLess(frame.loc[train, 'label_observed_at'].max(), frame.loc[valid, 'prediction_at'].min())
            self.assertFalse(set(frame.loc[train, 'duplicate_group']) & set(frame.loc[valid, 'duplicate_group']))
        self.assertTrue((~frame.loc[folds[-1][1], 'seen_listing']).any())

    def test_no_listing_observations_do_not_fall_back_to_sold_first(self):
        with self.assertRaisesRegex(ValueError, 'Too few'):
            forward_splits(population().assign(seen_listing=False))

    def test_minimum_validation_count_is_not_relaxed(self):
        frame = population()
        frame['seen_listing'] = frame.index.isin([100, 200, 300, 399])
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            forward_splits(frame, min_train=10, min_valid=20)
