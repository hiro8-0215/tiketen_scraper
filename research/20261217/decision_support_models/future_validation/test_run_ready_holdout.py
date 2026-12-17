import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from run_ready_holdout import check_output, run


class ReadyHoldoutTest(unittest.TestCase):
    def test_partial_cache_does_not_trigger_inference(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'price_semantic_features.json').write_text('{}', encoding='utf-8')
            with patch('run_ready_holdout.read_scope'), patch('run_ready_holdout.run_step') as step:
                report = run(path, path / 'demand', path / 'alternative')
            self.assertEqual(report['pending'], ['price_semantics', 'decision_semantics'])
            step.assert_not_called()

    def test_refuses_result_with_changed_prediction_bytes(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            out, meta = base / 'payload', base / 'report.json'
            out.write_bytes(b'original')
            hash_value = hashlib.sha256(b'original').hexdigest()
            meta.write_text(json.dumps({'sha': hash_value}), encoding='utf-8')
            self.assertTrue(check_output(meta, out, 'sha'))
            out.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'does not verify'):
                check_output(meta, out, 'sha')


if __name__ == '__main__':
    unittest.main()
