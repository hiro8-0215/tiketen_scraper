"""No-fitting regressions for the conservative cache-only label audit."""
import unittest
import pandas as pd
from audit_available_labels import add_label_columns, fresh_active, candidate_population


class AvailableLabelTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'ticket_id': ['a', 'b'], 'raw_description': ['known', 'missing'],
            'perf_date': ['2026-11-01']*2, 'perf_time': ['18:00']*2,
            'price': [5000, 5000], 'quantity': [1, 1], 'ticket_type': ['electronic']*2,
            'name_type': ['female']*2, 'status': ['listing']*2,
            'sold_at': pd.to_datetime([None, None]), 'sold_at_source': ['', ''],
            'observation_state': ['active']*2,
            'last_observed_at': pd.to_datetime(['2026-10-07 12:00:00']*2)})

    def test_missing_semantics_never_get_unknown_placeholder_comparability(self):
        import hashlib
        semantic = pd.DataFrame({'text_hash': [hashlib.sha256(b'known').hexdigest()],
            'semantic_seat_level': ['arena'], 'semantic_row_position': ['front'],
            'semantic_visibility': ['clear']})
        frame = add_label_columns(self.frame(), semantic)
        self.assertEqual(frame._semantic_known.tolist(), [True, False])
        self.assertEqual(candidate_population(frame).ticket_id.tolist(), ['a'])
        self.assertEqual(len(fresh_active(frame, pd.Timestamp('2026-10-07 12:00:00'))), 2)

    def test_unknown_sale_time_and_nonpositive_price_remain_excluded(self):
        semantic = pd.DataFrame(columns=['text_hash', 'semantic_seat_level',
                                        'semantic_row_position', 'semantic_visibility'])
        frame = add_label_columns(self.frame(), semantic)
        frame['_semantic_known'] = True
        frame.loc[0, 'status'] = 'sold'
        frame.loc[1, 'price'] = 0
        self.assertTrue(candidate_population(frame).empty)


if __name__ == '__main__':
    unittest.main()
