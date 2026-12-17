import unittest

import pandas as pd

from manual_features import join_manual_features
from manual_metadata_audit import compare_tables, tables


class ManualFeatureTests(unittest.TestCase):
    def setUp(self):
        self.files = {
            'tour': (
                'event_id,venue,artist_id,base_price,lottery_date,seat_rule,first_day,last_day,total_stages\n'
                'event,hall,b,9000,2026/11/01,1,2026/11/20,2026/11/23,3\n'
                'event,hall,a,9000,2026/11/01,2,2026/11/21,2026/11/24,2\n'
            ).encode(),
            'venue': b'venue,capacity\nhall,3000\n',
            'artist': b'artist_id,fc_members\na,1000\nb,2000\nc,3000\n',
        }

    def test_shared_event_uses_own_artist_and_tour_or_consensus(self):
        frame = pd.DataFrame({'event_id': ['event']*3, 'venue': ['hall']*3,
                              'group_slug': ['a', 'b', 'c'], 'logical_id': ['3', '1', '2']})
        joined = join_manual_features(frame, tables(self.files))
        self.assertEqual(joined.logical_id.tolist(), frame.logical_id.tolist())
        self.assertEqual(joined.fc_members.tolist(), [1000, 2000, 3000])
        self.assertEqual(joined.base_price.tolist(), [9000]*3)
        self.assertEqual(joined.total_stages.iloc[:2].tolist(), [2, 3])
        self.assertTrue(pd.isna(joined.total_stages.iloc[2]))

    def test_conflicting_facts_for_exact_artist_are_rejected(self):
        files = dict(self.files)
        files['tour'] += b'event,hall,b,1000,2026/11/01,1,2026/11/20,2026/11/23,3\n'
        with self.assertRaisesRegex(ValueError, 'conflicting rows'):
            tables(files)

    def test_numeric_and_date_formats_are_not_edits(self):
        after = dict(self.files)
        after['tour'] = after['tour'].replace(b'9000', b'9000.0').replace(b'2026/11/', b'2026-11-')
        after['venue'] += b'other,4000\n'
        report = compare_tables(tables(self.files), tables(after))
        self.assertEqual(report['tour']['edited_keys'], 0)
        self.assertEqual(report['venue']['added_keys'], 1)


if __name__ == '__main__':
    unittest.main()
