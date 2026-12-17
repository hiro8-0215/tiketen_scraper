from unittest import TestCase

import pandas as pd

from prospective_price import MIN_PRICE, active_cases, existing, features_only


class ProspectivePriceTests(TestCase):
    def test_source_features_are_identical_to_later_sale_scoring_features(self):
        origin = pd.Timestamp('2026-11-20 12:07:44')
        listing = pd.DataFrame({
            'event_id': ['e'], 'logical_id': ['e|ticket:1'], 'ticket_id': ['1'],
            'price': [30000], 'quantity': [2], 'raw_description': ['指定席のチケットをお譲りします。'],
            'source_file': ['snow-man_master.csv'], 'perf_date': ['2026-12-01'],
            'perf_time': ['18:00'], 'last_observed_at': origin,
            'status': ['listing'], 'observation_state': ['active'],
            'sold_at': [pd.NaT], 'sold_at_source': [''], 'public_ticket_status': ['listing'],
        })
        ready = active_cases(listing, origin)
        historical, _ = existing.scoring_rows(ready.assign(observed_sold_price=MIN_PRICE + 1,
                observed_sold_quantity=1, label_observed_at=origin + pd.Timedelta(days=3)), origin)
        forecast = features_only(ready, origin)
        pd.testing.assert_frame_equal(forecast, historical, check_exact=True)
        self.assertEqual(forecast.asof_ask.iloc[0], 30000)
        self.assertEqual(forecast.quantity.iloc[0], 2)
        self.assertTrue(forecast.price.isna().all())
        self.assertNotIn('label_observed_at', forecast)
