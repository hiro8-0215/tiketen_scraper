import unittest

import pandas as pd

from heldout_price_evaluation import paired_mae_difference, scoring_rows, training_overlap


class HoldoutPriceEvaluationTest(unittest.TestCase):
    def test_scoring_rows_separate_target_and_sale_fields(self):
        start = pd.Timestamp('2026-11-12 16:32')
        cases = pd.DataFrame({
            'logical_id': ['e|ticket:a'], 'ticket_id': ['a'], 'event_id': ['e'],
            'raw_description': ['アリーナ席 1枚'], 'status': ['listing'],
            'source_file': ['sixtones_master.csv'], 'perf_date': ['2026-12-31'],
            'price': [15000], 'quantity': [2], 'sold_at': [pd.NaT], 'sold_at_source': [''],
            'public_ticket_status': ['active'], 'observed_sold_price': [9000],
            'observed_sold_quantity': [1], 'label_observed_at': [start+pd.Timedelta(days=1)],
        })
        inputs, outcomes = scoring_rows(cases, start)
        self.assertTrue(inputs.price.isna().all())
        self.assertEqual(inputs.quantity.tolist(), [2])
        self.assertEqual(inputs.asof_ask.tolist(), [15000])
        self.assertFalse({'sold_at', 'observed_sold_price', 'observed_sold_quantity',
                          'label_observed_at'} & set(inputs))
        self.assertEqual(outcomes.price.tolist(), [9000])

    def test_training_overlap_reads_aliases_and_text_groups(self):
        buyer = pd.DataFrame({'logical_id': ['e|created:1', 'e|ticket:b', 'e|ticket:c'],
                              'ticket_id': ['new', 'b', 'c'],
                              '_evaluation_text_group': ['a', 'known', 'clean']})
        aliases = {'e|ticket:old': 'e|created:1', 'e|ticket:new': 'e|created:1'}
        keep_out = training_overlap(buyer, aliases, {'ticket:old'}, set(), {'known'})
        self.assertEqual(keep_out.tolist(), [True, True, False])

    def test_paired_difference_is_signed_and_never_invents_group_interval(self):
        frame = pd.DataFrame({'event_id': ['e', 'e'], 'price': [8000, 10000],
                              'model18': [9000, 9000], 'model16': [8000, 13000]})
        stat = paired_mae_difference(frame, 'model18', 'model16')
        self.assertEqual(stat['candidate_minus_baseline_yen'], -500)
        self.assertIsNone(stat['grouped_ci95_yen'])


if __name__ == '__main__':
    unittest.main()
