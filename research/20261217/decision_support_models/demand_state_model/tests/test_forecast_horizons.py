import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from config import HORIZONS_DAYS
from inference import supported_horizons
from modeling import enforce_monotonic_wide
import evaluate


class ForecastHorizonsTests(unittest.TestCase):
    def payload(self, horizons):
        return {name: {str(h): object() for h in horizons}
                for name in ['selected_features', 'models', 'temperatures']}

    def test_new_model_has_four_real_horizons(self):
        self.assertEqual(HORIZONS_DAYS, (1, 3, 5, 7))
        self.assertEqual(supported_horizons(self.payload(HORIZONS_DAYS)), HORIZONS_DAYS)

    def test_old_model_does_not_fabricate_five_day_predictions(self):
        payload = self.payload([1, 3, 7])
        self.assertEqual(supported_horizons(payload), (1, 3, 7))
        payload['supported_horizons'] = [1, 3, 5, 7]
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            supported_horizons(payload)

    def test_calibration_missing_is_detected(self):
        payload = self.payload(HORIZONS_DAYS)
        payload['temperatures'].pop('5')
        with self.assertRaisesRegex(ValueError, '5d'):
            supported_horizons(payload)

    def test_projection_includes_five_days_without_breaking_sum_to_one(self):
        f = pd.DataFrame({f'p_{state}_{h}d': [value]
            for h, sold, deleted in [(1, .2, .1), (3, .3, .2), (5, .1, .1), (7, .4, .2)]
            for state, value in [('sold', sold), ('deleted', deleted), ('active', 1-sold-deleted)]})
        result = enforce_monotonic_wide(f, HORIZONS_DAYS)
        for state in ['sold', 'deleted']:
            values = result[[f'p_{state}_{h}d' for h in HORIZONS_DAYS]].iloc[0].tolist()
            self.assertEqual(values, sorted(values))
        for h in HORIZONS_DAYS:
            self.assertAlmostEqual(result[[f'p_{s}_{h}d' for s in ['sold', 'deleted', 'active']]].sum(axis=1).iloc[0], 1)

    def test_evaluation_uses_actual_legacy_horizons_but_rejects_missing_new_rows(self):
        f = pd.DataFrame({'horizon_days': [1, 3, 7]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate, 'ARTIFACT_DIR', Path(tmp)):
            self.assertEqual(evaluate._evaluation_horizons(f), (1, 3, 7))
            (Path(tmp) / 'training_report.json').write_text(json.dumps({'supported_horizons': list(HORIZONS_DAYS)}))
            with self.assertRaisesRegex(ValueError, 'do not match'):
                evaluate._evaluation_horizons(f)


if __name__ == '__main__':
    unittest.main()
