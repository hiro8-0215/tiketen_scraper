import sys
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision import apply_policy, regret
from decision import summarize, opportunity_timing
from train_policy import _chronological_partitions_by_horizon, _mean_regret
import train_policy
import inference
import evaluate
from config import HORIZONS_DAYS


class DecisionTest(unittest.TestCase):
    def test_timing_diagnostic_never_claims_observed_purchase(self):
        frame=pd.DataFrame({'true_alternative':[1,1,1,0], 'true_state':[1,2,1,0],
            'first_alternative_observed_at':['2026-10-02','2026-10-04','2026-10-03',None],
            'exit_observed_at':['2026-10-03']*3+[None],
            'first_alternative_savings':[2000.,3000.,4000.,None],
            'best_alternative_savings':[5000.,5000.,5000.,None]})
        result=opportunity_timing(frame)
        self.assertFalse(result['actual_purchase_execution_observed'])
        self.assertEqual(result['alternative_observed_before_exit_detection'],1)
        self.assertEqual(result['alternative_observed_after_exit_detection'],1)
        self.assertEqual(result['same_detection_time_order_unknown'],1)
        self.assertEqual(result['mean_first_observed_savings_yen'],3000.)
        self.assertEqual(opportunity_timing(frame.drop(columns=['exit_observed_at']))['status'],
                         'insufficient_evidence')

    def test_evaluation_rejects_empty_five_day_holdout(self):
        frame = pd.DataFrame({'horizon_days': [1, 3, 7],
                              'landmark_at': pd.to_datetime(['2026-10-01'] * 3)})
        payload = {'profiles': {'balanced': {'5': {}}},
                   'holdout_start_by_horizon': {'5': '2026-10-01'}}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(evaluate, 'ARTIFACT_DIR', Path(tmp)), \
                patch.object(evaluate, 'load_oof', return_value=frame):
            (Path(tmp) / 'policy.json').write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, '5d.*no aligned holdout'):
                evaluate.evaluate()
            self.assertFalse((Path(tmp) / 'evaluation.json').exists())

    def test_five_day_policy_has_its_own_holdout(self):
        frame = pd.DataFrame([{'horizon_days': h,
            'landmark_at': pd.Timestamp('2026-01-01') + pd.Timedelta(days=i)}
            for h in HORIZONS_DAYS for i in range(40)])
        self.assertEqual(set(_chronological_partitions_by_horizon(frame)), {1, 3, 5, 7})

    def test_new_policy_refuses_oof_missing_five_days_before_grid_search(self):
        frame = pd.DataFrame({'horizon_days': [1, 3, 7]})
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(train_policy, 'ARTIFACT_DIR', Path(tmp)), \
                patch.object(train_policy, 'load_oof', return_value=frame), \
                patch.object(train_policy, '_candidates') as grid:
            with self.assertRaisesRegex(ValueError, 'all horizons'):
                train_policy.train()
            grid.assert_not_called()

    def test_inference_returns_four_horizons_and_rejects_missing_five_days(self):
        demand = pd.DataFrame({'ticket_id': ['t'], 'event_id': ['e'], 'price': [10000],
                               'as_of': ['2026-10-01'], 'fair_price': [12000]})
        alternative = demand[['ticket_id', 'event_id', 'price', 'as_of']].copy()
        policy = {'disappear_weight': .5, 'alternative_weight': .25,
                  'buy_threshold': .1, 'wait_threshold': .5}
        for h in HORIZONS_DAYS:
            demand[f'p_sold_{h}d'] = .2
            demand[f'p_deleted_{h}d'] = .1
            alternative[f'p_alternative_{h}d'] = .2
        with tempfile.TemporaryDirectory() as tmp, patch.object(inference, 'ARTIFACT_DIR', Path(tmp)):
            (Path(tmp) / 'policy.json').write_text(json.dumps({'profiles': {
                'balanced': {str(h): policy for h in HORIZONS_DAYS}}}))
            with patch('inference.pd.read_csv', side_effect=[demand, alternative]):
                result = inference.predict(Path('demand'), Path('alternative'))
                self.assertEqual(result.horizon_days.tolist(), [1, 3, 5, 7])
            with patch('inference.pd.read_csv', side_effect=[demand, alternative.drop(columns='p_alternative_5d')]):
                with self.assertRaisesRegex(ValueError, '5d'):
                    inference.predict(Path('demand'), Path('alternative'))

    def test_each_horizon_uses_its_own_chronological_boundary(self):
        rows = []
        for horizon, start in ((1, "2026-01-01"), (7, "2026-02-01")):
            for offset in range(40):
                rows.append({
                    "horizon_days": horizon,
                    "landmark_at": pd.Timestamp(start) + pd.Timedelta(days=offset),
                })
        partitions = _chronological_partitions_by_horizon(pd.DataFrame(rows))

        self.assertEqual(set(partitions), {1, 7})
        for training, validation in partitions.values():
            self.assertFalse(training.empty)
            self.assertFalse(validation.empty)
            self.assertLess(training.landmark_at.max(), validation.landmark_at.min())
            self.assertLess((training.landmark_at + pd.Timedelta(days=int(training.horizon_days.iloc[0]))).max(),
                            validation.landmark_at.min())

    def test_all_baselines_are_candidates_and_fast_loss_agrees(self):
        frame = pd.DataFrame({'discount_ratio':[.1,-.1], 'potential_savings':[3000,0],
                              'true_state':[1,0], 'true_alternative':[1,0]})
        profile = {'sold_miss_penalty':7500,'deleted_multiplier':.35}
        baselines = [p for p in train_policy._candidates() if p.get('policy_type')]
        self.assertEqual(len(baselines), 6)
        for p in baselines:
            self.assertEqual(_mean_regret(frame,p,profile), summarize(apply_policy(frame,p),profile)['mean_regret_yen'])

    def test_purchase_assumption_is_explicit_and_legacy_default_unchanged(self):
        from decision import assumption_sensitivity
        frame = pd.DataFrame({'action':['wait'], 'potential_savings':[3000],
                              'true_state':[1], 'true_alternative':[1]})
        profile = {'sold_miss_penalty':7500,'deleted_multiplier':.35}
        self.assertEqual(regret(frame,profile)[0], 0)
        self.assertEqual(regret(frame,profile,.5)[0], 3750)
        report = assumption_sensitivity(frame, profile)
        self.assertFalse(report['actual_purchase_execution_observed'])
        self.assertEqual(set(report['scenarios']), {'0.0','0.5','1.0'})
        with self.assertRaises(ValueError):
            regret(frame,profile,1.1)

    def test_short_dates_cannot_leak_label_windows_into_holdout(self):
        frame = pd.DataFrame({'horizon_days':[7]*6,
                              'landmark_at':pd.date_range('2026-10-01',periods=6)})
        with self.assertRaisesRegex(ValueError, 'purge'):
            _chronological_partitions_by_horizon(frame)

    def test_high_disappearance_and_discount_can_trigger_buy(self):
        frame = pd.DataFrame({"discount_ratio": [.20], "disappearance_probability": [.8], "p_alternative": [.1]})
        result = apply_policy(frame, {"disappear_weight": .5, "alternative_weight": .25, "buy_threshold": .1, "wait_threshold": .5})
        self.assertEqual(result.action.iloc[0], "buy_now")

    def test_deleted_has_smaller_wait_penalty_than_sold(self):
        base = pd.DataFrame({"action": ["wait", "wait"], "potential_savings": [0, 0], "true_state": [1, 2], "true_alternative": [0, 0]})
        values = regret(base, {"sold_miss_penalty": 10000, "deleted_multiplier": .3})
        self.assertEqual(values[0], 10000)
        self.assertEqual(values[1], 3000)

    def test_fast_grid_loss_matches_policy_summary(self):
        frame = pd.DataFrame({
            "discount_ratio": [.2, -.1, .05, .0],
            "disappearance_probability": [.8, .2, .5, .1],
            "p_alternative": [.1, .8, .4, .2],
            "potential_savings": [3000, 0, 1500, 500],
            "true_state": [1, 0, 2, 1],
            "true_alternative": [0, 1, 0, 1],
        })
        policy = {
            "disappear_weight": .5, "alternative_weight": .25,
            "buy_threshold": .1, "wait_threshold": .5,
        }
        profile = {"sold_miss_penalty": 10000, "deleted_multiplier": .3}
        expected = summarize(apply_policy(frame, policy), profile)["mean_regret_yen"]
        self.assertEqual(_mean_regret(frame, policy, profile), expected)


if __name__ == "__main__":
    unittest.main()
