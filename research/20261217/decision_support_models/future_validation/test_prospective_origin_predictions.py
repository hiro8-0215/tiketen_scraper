from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from prospective_origin_predictions import hash_text, read_source


class ProspectiveSourceTest(unittest.TestCase):
    def test_scoped_text_keys_use_the_same_whitespace_normalization(self):
        self.assertEqual(hash_text('  入場  '), hash_text('入場'))
        self.assertNotEqual(hash_text('入 場'), hash_text('入場'))

    def test_result_pair_cannot_be_used_for_prospective_inputs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            with (
                patch('prospective_origin_predictions.open_contract', return_value={}),
                patch('prospective_origin_predictions.read_scope', return_value=({}, {
                    'status': 'scoped', 'earliest_result_jst': '2026-11-27 12:00:00'})),
            ):
                with self.assertRaisesRegex(ValueError, 'source-only'):
                    read_source(path, path / 'contract.json')


if __name__ == '__main__':
    unittest.main()
