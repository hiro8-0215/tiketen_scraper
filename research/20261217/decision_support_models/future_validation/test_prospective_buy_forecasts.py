from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import prospective_buy_forecasts as buys


class ProspectiveBuyForecastTests(TestCase):
    def pair(self):
        time = pd.Timestamp('2026-11-20 12:07:44')
        common = dict(ticket_id='x', event_id='e', landmark_at=time, price=100.,
                      horizon_days=buys.HORIZONS)
        demand = pd.DataFrame({**common, 'recipe': 'multiclass', 'p_active': .8,
                               'p_sold': .15, 'p_deleted': .05, 'fair_price': 125.,
                               'market_price_q25': 80.})
        alternative = pd.DataFrame({**common, 'recipe': 'independent', 'p_alternative': .3})
        return buys.align_origin(demand, alternative)

    def test_pair_contains_source_features_but_no_labels(self):
        result = self.pair()
        self.assertEqual(len(result), len(buys.HORIZONS))
        self.assertTrue(np.allclose(result.discount_ratio, .2))
        self.assertTrue({'true_state', 'true_alternative', 'potential_savings'}.isdisjoint(result))

    def test_no_gate_falls_back_to_wait_and_gate_only_affects_direct_policy(self):
        pair = self.pair()
        models = {'first_offer': {}, 'market_residual': {},
                  'direct_buy': {name: {'model': None, 'price_domain': [1, 200], 'threshold': gate}
                                 for name, gate in [('no_gate', None), ('gated', .7)]}}
        zeros = np.zeros(len(pair))
        with patch.object(buys, 'infer', return_value=(np.zeros((len(pair), 6)), zeros)), \
                patch.object(buys, 'predict', return_value=(zeros, zeros, zeros)), \
                patch.object(buys, 'policy', return_value='wait'), \
                patch.object(buys, 'predict_score', return_value=pd.Series([.5, .8, .6, .9])):
            actions = buys.make_actions(pair, models, {'no_gate': {}, 'gated': {}})
        selected = actions.loc[actions.policy.eq('direct_buy') & actions.profile.eq('gated')]
        self.assertEqual(set(selected.loc[selected.action.eq('buy_now'), 'horizon_days']), {3, 7})
        self.assertEqual(int(actions.action.eq('buy_now').sum()), 2)
        with self.assertRaises(ValueError):
            buys.validate_actions(actions.assign(true_state=1))
