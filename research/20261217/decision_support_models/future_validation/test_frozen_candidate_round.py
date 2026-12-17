import unittest

import pandas as pd

from frozen_candidate_round import check_dates, decision_comparison, price_comparison


class FrozenRoundTest(unittest.TestCase):
    def setUp(self):
        self.contract = {'origin_strictly_after_jst': '2026-11-19 19:12:16'}
        self.proof = {
            'arrival_scope': {'from_utc_date': '2026-11-19', 'through_utc_date': '2026-11-26'},
            'evidence_hashes': {'arrival_evidence.jsonl': 'a-hash'},
            'observation_files_utc_days': ['2026-11-19', '2026-11-26']}

    def test_requires_disjoint_strict_origin_and_full_seven_days(self):
        start = pd.Timestamp('2026-11-20 00:00:00')
        self.assertEqual(check_dates(self.contract, start, start+pd.Timedelta(days=7), self.proof),
                         '2026-11-27 00:00:00')
        with self.assertRaisesRegex(ValueError, 'not strictly after'):
            check_dates(self.contract, pd.Timestamp('2026-11-19 19:12:16'),
                        pd.Timestamp('2026-12-01'), self.proof)
        with self.assertRaisesRegex(ValueError, 'Seven full days'):
            check_dates(self.contract, start, start+pd.Timedelta(days=7, seconds=-1), self.proof)
        with self.assertRaisesRegex(ValueError, 'whole seven days'):
            check_dates(self.contract, start, start+pd.Timedelta(days=7),
                        {**self.proof, 'observation_files_utc_days': ['2026-11-20', '2026-11-26']})

    def test_price_must_beat_both_references(self):
        metrics = {k: {'all': {'mae_yen': v}} for k, v in
                   [('model16', 10), ('asking_price_at_origin', 5), ('model18_refined', 7)]}
        gates = {'minimum_sold': 100, 'minimum_events': 5}
        result = price_comparison({'rows': 120, 'events': 8, 'metrics': metrics}, gates)
        self.assertEqual(result['status'], 'retain_baseline')
        result = price_comparison({'rows': 20, 'events': 8, 'metrics': metrics}, gates)
        self.assertEqual(result['status'], 'insufficient_support')

    def test_alternative_gate_does_not_count_unknown_as_absent(self):
        base = pd.DataFrame({'horizon_days': [1, 1, 1], 'true_alternative': [1, 0, -1],
                             'event_id': ['a', 'b', 'c'], 'p_alternative': [.6, .4, .4]})
        pred = pd.concat([base.assign(recipe='base'),
                          base.assign(recipe='new', p_alternative=[.9, .1, .1])], ignore_index=True)
        choice = {'baseline': 'base', 'candidate': 'new'}
        report = decision_comparison(pred, 'alternative', choice,
                                     {'minimum_no_offer': 2, 'minimum_no_offer_events': 2})
        self.assertEqual(report['1']['metrics']['new']['rows'], 2)
        self.assertEqual(report['1']['status'], 'insufficient_support')
        self.assertEqual(report['7']['status'], 'insufficient_support')


if __name__ == '__main__':
    unittest.main()
