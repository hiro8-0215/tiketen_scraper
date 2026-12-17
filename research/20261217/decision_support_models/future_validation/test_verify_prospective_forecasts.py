import unittest

import pandas as pd

from verify_prospective_forecasts import check_origin, match_rows


class ProspectiveForecastAuditTest(unittest.TestCase):
    def setUp(self):
        self.origin = pd.Timestamp('2026-11-20 12:07:44')
        x = pd.DataFrame({'ticket_id': 'old', 'event_id': 'event', 'landmark_at': self.origin,
                          'horizon_days': [1,3,5,7], 'recipe': 'independent',
                          'p_alternative': [.2,.3,.5,.7], 'price': 12000.})
        self.rows = pd.concat([x, x.assign(recipe='pooled_shallow')], ignore_index=True)
        self.names = {'baseline':'independent', 'candidate':'pooled_shallow'}

    def test_all_expected_horizons_and_no_outcome_columns(self):
        check_origin(self.rows, self.origin, 'alternative', self.names)
        with self.assertRaisesRegex(ValueError, 'outcome columns'):
            check_origin(self.rows.assign(true_alternative=0), self.origin, 'alternative', self.names)
        revised = self.rows.copy()
        revised.loc[2,'p_alternative'] = .1
        with self.assertRaisesRegex(ValueError, 'decreasing'):
            check_origin(revised, self.origin, 'alternative', self.names)

    def test_label_join_may_change_alias_but_not_probability(self):
        scored = self.rows.assign(ticket_id='event|ticket:canonical', true_alternative=0)
        aliases = {'event|ticket:old':'event|ticket:canonical'}
        result = match_rows(self.rows, scored, 'alternative', aliases)
        self.assertEqual(result['rows'], 8)
        self.assertEqual(result['max_abs_probability_difference'], 0.)
        scored.loc[0,'p_alternative'] += .01
        with self.assertRaisesRegex(ValueError, 'sealed probabilities'):
            match_rows(self.rows, scored, 'alternative', aliases)


if __name__ == '__main__':
    unittest.main()
