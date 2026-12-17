from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import pandas as pd

from register_candidate_origin import REPOSITORY, record_origin


class RegisterOriginTest(unittest.TestCase):
    def test_origin_uses_observation_time_not_git_save_time(self):
        expected = pd.Timestamp('2026-11-20 12:08:00')
        contents = pd.DataFrame({'event_id': ['a'], 'last_observed_at': [expected]})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = root / 'contract.json'
            contract.write_text('{}', encoding='utf-8')
            log = 'observation_20261120.jsonl'
            (root/log).write_text('', encoding='utf-8')
            (root/'snapshot_evidence.json').write_text(json.dumps({
                'commit':'a'*40, 'schema':'git_snapshot_evidence_v1', 'repository':REPOSITORY,
                'evidence_hashes':{log:'declared'}}), encoding='utf-8')
            with (
                patch('register_candidate_origin.load_raw', return_value=contents),
                patch('register_candidate_origin.canonical_frame', side_effect=lambda f: f),
                patch('register_candidate_origin.fresh_active', return_value=contents),
                patch('register_candidate_origin.coverage_records', return_value=[
                    {'observed_at_utc': '2026-11-20T03:08:00Z'}]),
            ):
                saved = pd.Timestamp('2026-11-20T03:12:00Z')
                earlier = '2026-11-19 19:12:16'
                record = record_origin(contract, earlier, root, saved,
                                       pd.Timestamp('2026-11-20T03:30:00Z'))
                self.assertEqual(record['observed_origin_jst'], str(expected))
                self.assertEqual(record['earliest_result_jst'], '2026-11-27 12:08:00')
                with self.assertRaisesRegex(ValueError, 'prospectively'):
                    record_origin(contract, earlier, root, saved, pd.Timestamp('2026-11-27T03:09:00Z'))
                with self.assertRaisesRegex(ValueError, 'overlaps'):
                    record_origin(contract, str(expected), root, saved, pd.Timestamp('2026-11-20T03:30:00Z'))


if __name__ == '__main__':
    unittest.main()
