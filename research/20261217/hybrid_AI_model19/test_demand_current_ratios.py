import unittest

import numpy as np
import pandas as pd

from demand_current_ratios import CHECKS,FIELDS,gate,ratios
from test_demand_inventory_evidence import ORIGIN


class CurrentInventoryRatioTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({'ticket_id':[str(i) for i in range(120)],'event_id':'e',
            'landmark_at':ORIGIN,'last_observed_at':ORIGIN,'price':7500.,'days_until_event':20.,
            'quantity':1.,'market_price_median':5000.,'market_price_q25':4000.,
            'market_price_q75':6000.,'market_active_count':120,'market_cheaper_active_count':20})

    def test_ratios_do_not_depend_on_the_same_market_replication(self):
        raw=self.fixture()
        a=ratios(raw)
        b=ratios(raw.assign(market_active_count=12000,market_cheaper_active_count=2000))
        np.testing.assert_array_equal(a[list(FIELDS)],b[list(FIELDS)])
        invalid=ratios(raw.assign(market_cheaper_active_count=121))
        self.assertTrue(invalid.relative_cheaper_share.isna().all())

    def test_market_ratio_shift_and_short_dates_still_abstain(self):
        raw=self.fixture()
        f=ratios(raw)
        profile={k:[float(f[k].iloc[0]),float(f[k].iloc[0])] for k in CHECKS}
        self.assertTrue(gate(f,profile,ORIGIN).serve.all())
        for data,reason in ((f.assign(days_until_event=.5),'days_until_event'),
                            (f.assign(relative_cheaper_share=.5),'relative_cheaper_share')):
            result=gate(data,profile,ORIGIN)
            self.assertTrue(result.reasons.eq('distribution_shift').all())
            self.assertIn(reason,result.shift['e']['shift_fields'])


if __name__=='__main__':
    unittest.main()
