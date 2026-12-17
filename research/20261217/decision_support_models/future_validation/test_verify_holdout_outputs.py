import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from fit_first_common import HORIZONS
from verify_holdout_outputs import validate_forecast, verify_buy


class VerifyHoldoutOutputsTest(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp('2026-11-11 03:05:26')
        self.alternative = pd.DataFrame([
            dict(origin='one', landmark_at=self.t, event_id='e', ticket_id=f't{i}',
                 horizon_days=h, horizon_complete=h < 7, recipe='independent',
                 true_alternative=i if h < 7 else -1, p_alternative=(i+1)*.15 + h*.01,
                 potential_savings=1000*i if h < 7 else np.nan)
            for i in (0, 1) for h in HORIZONS])
        items = {}
        for h, rows in self.alternative.groupby('horizon_days'):
            item = {'confirmed_counts': {'0': int(h < 7), '1': int(h < 7)},
                    'unknown_rows': 2*int(h == 7)}
            if h < 7:
                item['log_loss'] = log_loss(rows.true_alternative, rows.p_alternative, labels=[0, 1])
            items[str(h)] = item
        self.alt_report = {'score': {'independent': items}}

    def test_alternative_censoring_instead_of_false_negatives(self):
        value = validate_forecast(self.alternative, self.alt_report, 'alternative')
        self.assertEqual(value['independent']['7']['unknown_rows'], 2)
        broken = self.alternative.copy()
        broken.loc[broken.horizon_days.eq(7), 'true_alternative'] = 0
        with self.assertRaisesRegex(ValueError, 'censoring'):
            validate_forecast(broken, self.alt_report, 'alternative')

    def test_alternative_rejects_impossible_decreasing_probability(self):
        broken = self.alternative.copy()
        broken.loc[broken.horizon_days.eq(7), 'p_alternative'] = 0
        with self.assertRaisesRegex(ValueError, 'nonmonotone'):
            validate_forecast(broken, self.alt_report, 'alternative')

    def test_buy_recomputed_from_joint_labels_only(self):
        alternative = self.alternative.loc[self.alternative.horizon_days.eq(1)].copy()
        alternative.loc[alternative.ticket_id.eq('t1'), ['true_alternative','potential_savings']] = [-1,np.nan]
        demand = alternative.assign(true_state=1)
        rows = demand.assign(pairing='baseline', profile='balanced', policy='wait',
                             action='wait', outcome_known=[True, False])
        sample = {'rows': 1, 'mean_regret_yen': 7500., 'median_regret_yen': 7500., 'actions': {'wait': 1}}
        report = {'actual_purchases_observed': False, 'evaluation': {'one': {'1': {
            'cohort': {'all_aligned': 2, 'both_confirmed': 1, 'unknown_either': 1,
                       'confirmed_alternative_negative': 1},
            'pairings': {'baseline': {'balanced': {'wait': {str(w): sample.copy() for w in (0., .5, 1.)}}}}
        }}}}
        scored = verify_buy(demand, alternative, rows, report)
        self.assertEqual(scored['verified_scenario_scores'], 3)
        broken = rows.assign(outcome_known=True)
        with self.assertRaisesRegex(ValueError, 'included an unknown'):
            verify_buy(demand, alternative, broken, report)


if __name__ == '__main__':
    unittest.main()
