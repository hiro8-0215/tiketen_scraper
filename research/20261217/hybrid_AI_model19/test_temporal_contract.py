import sys
import unittest

import pandas as pd

from bridge_match import attach
from registration import ROOT, PROTOCOL, read, validate_schedules
from temporal_price import SCHEMA, choose_prior

sys.path.insert(0, str(ROOT/'hybrid_AI_model18'))


class TemporalContractTests(unittest.TestCase):
    def test_disjoint_prospective_windows(self):
        p = read(PROTOCOL)
        dates = pd.date_range('2026-12-04T12:00:00+09:00', periods=5, freq='7D')
        schedule = [x.isoformat() for x in dates]
        self.assertEqual(len(validate_schedules('2026-12-03T12:00+09:00', schedule, p)), 5)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_schedules('2026-12-03T12:00+09:00', [dates[0].isoformat(),
                (dates[1]-pd.Timedelta(seconds=1)).isoformat(), *schedule[2:]], p)
        with self.assertRaisesRegex(ValueError, 'five'):
            validate_schedules('2026-12-03T12:00+09:00', schedule[:2], p)

    def test_reference_not_using_asking_price(self):
        self.assertFalse(any('ask' in column for schema in SCHEMA.values() for column in schema))

    def test_all_forecast_rows_purge_sales_alias_and_description(self):
        cases = pd.DataFrame({
            'logical_id': list('abcde'), 'duplicate_group': list('hijkl'),
            'origin': pd.to_datetime(['2026-11-08']*4 + ['2026-11-17']),
            'available_at': pd.to_datetime(['2026-11-19']*3 + ['2026-11-20', '2026-11-19']),
        })
        test = pd.DataFrame({'physical_id': ['b', 'x'], 'duplicate_group': ['m', 'j']})
        clean = choose_prior(cases, test, pd.Timestamp('2026-11-20'))
        self.assertEqual(clean.logical_id.tolist(), ['a'])

    def test_bridge_match_uses_time_and_identity_and_keeps_missing(self):
        t = pd.Timestamp('2026-11-20')
        forecasts = pd.DataFrame({'origin': [t, t-pd.Timedelta(days=1)], 'event_id': ['e','e'],
                                  'ticket_id': ['raw','raw'], 'physical_id': ['e|id','e|id'],
                                  'past_market': [4000., 3000.]})
        frame = pd.DataFrame({'landmark_at': [t, t, t+pd.Timedelta(days=1)], 'event_id': ['e']*3,
                              'ticket_id': ['e|id', 'no_match', 'e|id'],
                              'source_ticket_id': ['raw', 'other', 'raw'], 'price': [6000.]*3})
        bridged = attach(frame, forecasts)
        self.assertEqual(bridged.market_reference_oof.iloc[0], 4000.)
        self.assertEqual(bridged.ask_relative_to_oof.iloc[0], 1.5)
        self.assertTrue(bridged.market_reference_oof.iloc[1:].isna().all())
