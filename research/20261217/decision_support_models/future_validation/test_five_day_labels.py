"""Label-only regression tests; never load or fit a real model."""
import unittest
from unittest.mock import Mock, patch
import pandas as pd
from snapshot_worker import export_missing_labels


class FiveDayLabelsTests(unittest.TestCase):
    def setUp(self):
        self.moment = pd.Timestamp('2026-10-01 12:00:00')
        self.frame = pd.DataFrame({'ticket_id': ['a', 'b'],
            'performance_at': pd.to_datetime(['2026-11-01', '2026-10-05']),
            'price': [10000, 20000], 'state_1d': [0, 1]})
        self.later = pd.DataFrame({'logical_id': ['x', 'y']}).set_index('logical_id')

    def test_five_day_demand_export_does_not_require_five_day_weights(self):
        before = self.frame.copy()
        with patch('snapshot_worker.snapshot_end', return_value=self.moment + pd.Timedelta(days=5)), \
                patch('snapshot_worker.label_with_active_evidence', return_value=1) as label:
            result = export_missing_labels(self.frame, 'demand', [1, 5], self.later,
                                           self.moment, {'a': 'x', 'b': 'y'})
        self.assertEqual(result.state_5d.tolist(), [1, -1])
        self.assertTrue(all(call.args[3] == 5 for call in label.call_args_list))
        pd.testing.assert_series_equal(result.price, before.price)
        pd.testing.assert_series_equal(result.state_1d, before.state_1d)

    def test_immature_five_day_demand_is_unknown_not_a_training_target(self):
        with patch('snapshot_worker.snapshot_end', return_value=self.moment + pd.Timedelta(days=4)), \
                patch('snapshot_worker.label_with_active_evidence') as label:
            result = export_missing_labels(self.frame, 'demand', [5], self.later,
                                           self.moment, {})
        self.assertEqual(result.state_5d.tolist(), [-1, -1])
        label.assert_not_called()

    def test_five_day_alternative_exports_its_own_labels_and_savings(self):
        labeler = Mock()
        labeler.for_horizon.return_value = ([0, 1], [0, 3000])
        with patch('snapshot_worker.snapshot_end', return_value=self.moment + pd.Timedelta(days=5)):
            result = export_missing_labels(self.frame, 'alternative', [5], self.later,
                                           self.moment, {}, labeler)
        self.assertEqual(result.alternative_5d.tolist(), [0, 1])
        self.assertEqual(result.potential_savings_5d.tolist(), [0, 3000])
        self.assertEqual(labeler.for_horizon.call_args.args[-1], 5)


if __name__ == '__main__':
    unittest.main()
