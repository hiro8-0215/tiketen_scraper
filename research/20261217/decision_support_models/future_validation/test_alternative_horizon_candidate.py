import unittest

import pandas as pd

from alternative_horizon_candidate import RECIPES, poll_time, select_recipe, training_parts
from fit_first_common import HORIZONS


class AlternativeHorizonCandidateTest(unittest.TestCase):
    def test_training_does_not_cast_unknown_to_negative(self):
        training = pd.DataFrame({'price': [10000, 20000, 30000],
                                 **{f'alternative_{h}d': [-1, 0, 1] for h in HORIZONS}})
        for x, y in training_parts(training, ['price']).values():
            self.assertEqual(x.price.tolist(), [20000, 30000])
            self.assertEqual(y.tolist(), [0, 1])
        training['alternative_7d'] = [-1, -1, 1]
        with self.assertRaisesRegex(ValueError, '7d lacks confirmed training classes'):
            training_parts(training, ['price'])

    def test_selection_uses_only_scorable_development_horizons(self):
        scores = {r: {'1': {'log_loss': l}, '3': {'log_loss': l},
                      '5': {'status': 'insufficient_both_classes'},
                      '7': {'status': 'insufficient_both_classes'}}
                  for r, l in zip(RECIPES, [.4, .2, .3])}
        self.assertEqual(select_recipe(scores), 'pooled_full')

    def test_poll_clock_cannot_mix_utc_and_local_days(self):
        self.assertEqual(poll_time({'observed_at_utc': '2026-10-14T15:05:54Z'}),
                         pd.Timestamp('2026-10-15 00:05:54'))
        self.assertEqual(poll_time({'observed_at': '2026-10-15 00:05:54'}),
                         pd.Timestamp('2026-10-15 00:05:54'))


if __name__ == '__main__':
    unittest.main()
