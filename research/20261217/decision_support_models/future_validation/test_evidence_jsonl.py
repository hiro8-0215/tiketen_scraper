import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evidence_jsonl import decode_records, read_records
from observation import arrival_records, coverage_records
from import_evidence import import_evidence


class JsonlTests(unittest.TestCase):
    def test_unicode_separators_are_content_not_record_boundaries(self):
        description = 'seat\u2028name\u2029conditions\u0085end'
        record = {'ticket_id': 't', 'after': {'event_id': 'e', 'raw_description': description}}
        data = (json.dumps(record, ensure_ascii=False) + '\r\n\n' +
                json.dumps(record, ensure_ascii=False)).encode('utf-8')
        self.assertEqual(list(decode_records(data, 'test.jsonl')), [record, record])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'arrival_evidence.jsonl'
            path.write_bytes(data)
            self.assertEqual(list(read_records(path)), [record, record])
            self.assertEqual(arrival_records(folder), {('e', 't'): [record, record]})
            (folder / 'observation_20261001.jsonl').write_bytes(data)
            self.assertEqual(coverage_records([folder]), [record, record])

    def test_truncated_evidence_still_fails_with_physical_line_and_path(self):
        data = b'{"ticket_id": "t", "after": {"event_id": "e"}}\n\n{"text": "truncated'
        with self.assertRaisesRegex(json.JSONDecodeError, 'input.jsonl: physical line 3: Unterminated'):
            list(decode_records(data, 'input.jsonl'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'arrival_evidence.jsonl'
            path.write_bytes(data)
            with self.assertRaisesRegex(json.JSONDecodeError, 'arrival_evidence.jsonl: physical line 3'):
                arrival_records(path.parent)

    def test_non_object_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'physical line 1: expected a JSON object'):
            list(decode_records(b'[1, 2]\n', 'input.jsonl'))

    def test_import_and_arrival_round_trip_preserves_unicode_text(self):
        observation = {'observed_at_timezone': 'UTC', 'observed_at_utc': '2026-10-01T00:00:00Z'}
        change = dict(observation, newly_observed_id=True, ticket_id='t',
                      after={'event_id': 'e', 'raw_description': 'a\u2028b\u2029c'})
        change['first_api_quote']={'schema_version':'first_active_api_quote_v1',
                                   'observed_at_utc':observation['observed_at_utc'],
                                   'after':dict(change['after'],price='9000')}
        masters = b'csv-data'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'a_master.csv').write_bytes(masters)
            responses = [b'commit', b'a_master.csv\nobservation_20261001.jsonl\nticket_changes_20261001.jsonl\n',
                         masters, (json.dumps(observation) + '\n').encode(),
                         (json.dumps(change, ensure_ascii=False) + '\n').encode()]
            with patch('import_evidence.subprocess.check_output', side_effect=responses):
                result = import_evidence(Path('clone'), 'ref', folder)
            self.assertEqual(result['arrival_evidence_rows'], 1)
            self.assertEqual(arrival_records(folder)[('e', 't')][0]['after'], change['after'])
            self.assertEqual(arrival_records(folder)[('e', 't')][0]['first_api_quote'], change['first_api_quote'])
            self.assertEqual((folder / 'a_master.csv').read_bytes(), masters)


if __name__ == '__main__':
    unittest.main()
