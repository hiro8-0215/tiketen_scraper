import unittest

import numpy as np
import pandas as pd

from market_scale import DAYS, add_ratios, apply_mix
from observed_burst import audit, safe_created_date
from scale_compare import validate_clock


class MarketScaleTests(unittest.TestCase):
    def test_ratios_are_invariant_to_event_size(self):
        count = [100., 1000., 0.]
        data = pd.DataFrame({'market_active_count':count, 'market_price_median':5000.,
                             'market_price_min':3000.,'market_price_q25':4000.,'market_price_q75':6000.,
                             **{f'market_{action}_{h}d': np.array(count)*ratio
                                for action,ratio in [('new',.2),('sold',.1),('deleted',.05)] for h in DAYS}})
        result = add_ratios(data)
        self.assertAlmostEqual(result.inventory_3d_turnover.iloc[0], result.inventory_3d_turnover.iloc[1])
        self.assertTrue(pd.isna(result.inventory_3d_turnover.iloc[-1]))

    def test_global_calibration_preserves_order_and_probability_mass(self):
        prior = np.array([[.90,.08,.02],[.8,.15,.05],[.70,.20,.10],[.65,.23,.12]])
        guess = np.array([[[.95,.03,.02],[.85,.10,.05],[.78,.16,.06],[.75,.17,.08]]])
        after=apply_mix(guess,prior,.35)
        np.testing.assert_allclose(after.sum(axis=-1),1.)
        self.assertTrue((np.diff(after[:,:,1:],axis=1)>=0).all())
        with self.assertRaisesRegex(ValueError,'cumulative'):
            apply_mix(guess,prior[::-1],.2)

    def test_calibration_outcome_must_be_archived_before_replay(self):
        t = pd.Timestamp('2026-11-11')
        a,b,c,d = [t+pd.Timedelta(days=n) for n in (1,4,6,8)]
        test=d+pd.Timedelta(seconds=1)
        validate_clock(t,[(a,b),(c,d)],test)
        with self.assertRaisesRegex(ValueError,'before validation'):
            validate_clock(t,[(a,b),(c,d)],d)

    def test_first_seen_burst_not_ascribed_to_actual_creation(self):
        t=pd.Timestamp('2026-11-20 12:00')
        f=pd.DataFrame({'landmark_at':t, 'first_observed_at':[t]*30+[t-pd.Timedelta(days=1)]*20,
                        'event_id':'evt','created_at_unix':[np.nan]*49+[1e160]})
        result=audit(f)
        self.assertEqual(result['flagged_events'],1)
        self.assertEqual(result['largest_recent_15m_bin'],30)
        self.assertEqual(result['plausible_creation_time_at_or_before_first_observed'],0)
        self.assertTrue(safe_created_date(pd.Series([np.nan,1e160]),t).isna().all())
