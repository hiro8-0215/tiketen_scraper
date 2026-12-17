import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from workflow import observation_deadline, split_inputs


class ObservationDeadlineTests(unittest.TestCase):
    latest = pd.Timestamp('2026-11-11 14:32:41')

    def test_date_only_includes_late_observations(self):
        cutoff = observation_deadline('2026-10-27', self.latest, '--cutoff')
        self.assertEqual(cutoff, pd.Timestamp('2026-10-27 23:59:59.999999999'))

    def test_latest_date_uses_last_saved_observation(self):
        self.assertEqual(observation_deadline('2026-11-11', self.latest, '--end'), self.latest)
        self.assertEqual(observation_deadline(None, self.latest, '--end'), self.latest)

    def test_date_after_data_is_not_silently_replaced(self):
        with self.assertRaisesRegex(ValueError, '最終観測日'):
            observation_deadline('2026-11-12', self.latest, '--end')

    def test_explicit_time_is_preserved(self):
        self.assertEqual(observation_deadline('2026-10-27 12:00:00', self.latest, '--cutoff'),
                         pd.Timestamp('2026-10-27 12:00:00'))

    def test_malformed_and_partial_dates_are_rejected(self):
        for value in ('11-11', '2026-02-30', '2026-11'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'YYYY-MM-DD'):
                observation_deadline(value, self.latest, '--cutoff')

    def test_actual_split_assigns_boundary_days_and_respects_label_time(self):
        clock = pd.to_datetime(['2026-10-27 22:00', '2026-10-27 22:30',
                               '2026-10-28 00:00', '2026-11-11 10:00'], format='mixed')
        sold = pd.to_datetime(['2026-10-27 23:59', '2026-10-28 00:00',
                              '2026-10-28 01:00', str(self.latest)], format='mixed')
        rows = pd.DataFrame(dict(logical_id=['a', 'b', 'c', 'd'], ticket_id=['a', 'b', 'c', 'd'],
                                 status='sold', price=5000, event_id='e', raw_description='有効な説明文です',
                                 prediction_at=clock, first_observed_at=clock, label_observed_at=sold,
                                 seen_listing=True, timestamp_valid=True))
        args = SimpleNamespace(stage='backtest', cutoff='2026-10-27', end='2026-11-11')
        ref = dict(baseline={'training_cutoff': '2026-09-07'},
                   population=pd.DataFrame(columns=['logical_ticket_id', 'ticket_id']))
        with patch('workflow.snapshots', return_value=(rows, self.latest)):
            _, train, future, _, end, _ = split_inputs(args, ref)
        self.assertEqual(train.ticket_id.tolist(), ['a'])
        self.assertEqual(future.ticket_id.tolist(), ['c', 'd'])
        self.assertEqual(end, self.latest)
