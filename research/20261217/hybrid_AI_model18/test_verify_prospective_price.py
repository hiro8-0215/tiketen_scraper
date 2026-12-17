from unittest import TestCase

import pandas as pd

from verify_prospective_price import COLUMNS, match_prices, validate_forecast


class VerifyProspectivePriceTests(TestCase):
    def setUp(self):
        self.saved = pd.DataFrame([['e|ticket:1', '1', 'e', 10000, 2, 9200, 9500, 9600, 9000, 10000],
                                   ['e|ticket:2', '2', 'e', 11000, 1, 9300, 9500, 9700, 9000, 11000]],
                                  columns=COLUMNS)

    def test_mature_sales_can_be_subset_and_reconciled_by_confirmed_alias(self):
        scored = self.saved.iloc[:1].assign(logical_id='e|created:42', price=10500,
                                           observed_sold_quantity=1)
        result = match_prices(self.saved, scored, {'e|ticket:1': 'e|created:42'})
        self.assertEqual(result, {'matched_sales': 1, 'max_abs_difference_yen': 0.})

    def test_changed_price_or_missing_physical_listing_cannot_pass(self):
        with self.assertRaises(ValueError):
            match_prices(self.saved, self.saved.iloc[:1].assign(model18_refined=9800), {})
        with self.assertRaises(ValueError):
            match_prices(self.saved, self.saved.iloc[:1].assign(logical_id='e|ticket:3'), {})
        with self.assertRaises(AssertionError):
            match_prices(self.saved, self.saved.iloc[:1].assign(quantity=1), {})
        with self.assertRaises(ValueError):
            validate_forecast(self.saved.assign(observed_sold_price=10000))
