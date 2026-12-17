import unittest
from unittest.mock import patch
import pandas as pd
from dataset import partitions, boundaries, apply_boundaries, features


class TemporalTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(logical_id=['a','b','c','d'], ticket_id=['a','b','c','d'],
            event_id=['e']*4, status=['sold']*4, price=[10000,20000,30000,140000],
            raw_description=['valid description']*4,
            first_observed_at=pd.to_datetime(['2026-01-01','2026-01-02','2026-01-05','2026-01-06']),
            label_observed_at=pd.to_datetime(['2026-01-02','2026-01-10','2026-01-06','2026-01-07']),
            timestamp_valid=[True]*4))

    def test_delayed_sale_not_in_training(self):
        train, _, _, _ = partitions(self.frame(), pd.Timestamp('2026-01-04'), pd.Timestamp('2026-01-11'))
        self.assertNotIn('b', set(train.logical_id))

    def test_future_labels_do_not_change_training_bounds(self):
        original = self.frame()
        changed = original.copy()
        changed.loc[2:, 'price'] = 2000
        a = partitions(original, pd.Timestamp('2026-01-04'), pd.Timestamp('2026-01-11'))[3]
        b = partitions(changed, pd.Timestamp('2026-01-04'), pd.Timestamp('2026-01-11'))[3]
        pd.testing.assert_frame_equal(a, b)

    def test_unseen_event_uses_fixed_global_range(self):
        frame = self.frame()
        row = frame.iloc[[2]].assign(event_id='unseen')
        self.assertEqual(len(apply_boundaries(row, boundaries(frame.iloc[:2]))), 1)

    def test_prior_excludes_self_and_not_yet_observed_sales(self):
        frame = self.frame()
        with patch('dataset.prepare_dataset_from_snapshot', side_effect=lambda x, prepared: prepared), patch('dataset.engineer', side_effect=lambda x:x):
            result = features(frame.iloc[[2]], frame)
        self.assertEqual(result.event_prior_sold_count.iloc[0], 1)
        self.assertEqual(result.event_prior_sold_mean.iloc[0], 10000)


if __name__ == '__main__':
    unittest.main()
