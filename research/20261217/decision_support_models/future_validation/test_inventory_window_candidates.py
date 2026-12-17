from datetime import date
import json
import unittest

import pandas as pd

from inventory_window_candidates import covered_events, find_candidates, read_polls, spans


class InventoryWindowCandidatesTest(unittest.TestCase):
    def test_exact_gap_limit_preserves_span_but_larger_gap_breaks_it(self):
        t = pd.Timestamp('2026-11-09')
        points = [t+pd.Timedelta(hours=x) for x in [0, 2, 4, 7, 9]]
        self.assertEqual(spans(points+points), [(points[0], points[2]), (points[3], points[4])])

    def test_event_requires_both_boundaries_and_contiguous_polls(self):
        t = pd.Timestamp('2026-11-09 12:00')
        one = pd.Timedelta(days=1)
        result = {'covered': [(t-one, t+one)],
                  'no start': [(t+pd.Timedelta(seconds=1), t+one)],
                  'gap': [(t-one,t), (t+pd.Timedelta(hours=3), t+one)],
                  'no end': [(t-one, t+one-pd.Timedelta(seconds=1))]}
        self.assertEqual(covered_events(result,t,1), ['covered'])
        grid = find_candidates(result, date(2026,11,9), date(2026,11,9), [12], horizons=(1,))
        self.assertEqual(grid[0]['events'], ['covered'])

    def test_failed_inventory_poll_does_not_enter_the_valid_chain(self):
        base = {'event_id': 'event', 'observed_at_utc': '2026-11-09T03:00:00Z'}
        data = '\n'.join(json.dumps(dict(base, complete=ok)) for ok in (False, True)).encode()
        result, attempts, accepted = read_polls(['log'], lambda _: data)
        self.assertEqual((attempts,accepted), (2,1))
        t = pd.Timestamp('2026-11-09 12:00')
        self.assertEqual(result, {'event': [(t,t)]})


if __name__ == '__main__':
    unittest.main()
