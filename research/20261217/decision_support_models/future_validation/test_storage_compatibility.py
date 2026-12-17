"""Equivalent inputs and Git evidence matching across all supported storage."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import drive_backup_parts as backup
from import_evidence import import_evidence, change_log_records
from snapshot_inputs import load_raw, prepare_snapshot
from snapshot_storage import canonical_hashes


class StorageCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plain = self.root / 'plain'
        self.plain.mkdir()
        text = io.StringIO(newline='')
        writer = csv.writer(text, lineterminator='\r\n')
        writer.writerow(['ticket_id', 'event_id', 'status', 'first_observed_at', 'last_observed_at',
                         'sold_at', 'observation_state', 'raw_description'])
        writer.writerow(['001', 'event', 'listing', '2026-10-27 00:00:00',
                         '2026-10-27 01:00:00', '', 'active', '日本語\n複数行'])
        self.raw = ('\ufeff' + text.getvalue()).encode('utf-8')
        self.name = 'snow-man_master.csv'
        (self.plain / self.name).write_bytes(self.raw)

    def variants(self):
        zipped, split = self.root / 'gzip', self.root / 'parts'
        zipped.mkdir()
        (zipped / (self.name + '.gz')).write_bytes(gzip.compress(self.raw, mtime=0))
        backup.split_csv(self.plain / self.name, split, limit=300)
        return [self.plain, zipped, split]

    def test_frames_and_normalized_names_match_not_part_filenames(self):
        expected = load_raw(self.plain)
        for i, folder in enumerate(self.variants()):
            actual = load_raw(folder)
            pd.testing.assert_frame_equal(expected, actual)
            self.assertEqual(actual.ticket_id.tolist(), ['001'])
            target = prepare_snapshot(folder, self.root / f'normalized{i}')
            self.assertEqual([p.name for p in target.glob('*_master.csv')], [self.name])

    def test_evidence_hashes_use_original_bytes_and_timestamp_converts_once(self):
        for folder in self.variants():
            meta = {'csv_hashes': canonical_hashes(folder), 'evidence_hashes': {},
                    'naive_observation_timezone': 'UTC', 'timezone_proven_from': '2026-09-27T00:00:00Z'}
            (folder / 'snapshot_evidence.json').write_text(json.dumps(meta), encoding='utf-8')
            actual = load_raw(folder)
            self.assertEqual(actual.last_observed_at.iloc[0], pd.Timestamp('2026-10-27 10:00:00'))
            self.assertEqual(actual.source_file.iloc[0], self.name)

    def test_header_only_original_master_is_retained_after_normalization(self):
        (self.plain / 'empty_master.csv').write_bytes(self.raw.split(b'\r\n')[0] + b'\r\n')
        target = prepare_snapshot(self.plain, self.root / 'out')
        self.assertTrue((target / 'empty_master.csv').is_file())
        self.assertTrue(pd.read_csv(target / 'empty_master.csv').empty)

    def mock_git(self, files):
        def read(args):
            if args[3] == 'rev-parse':
                return b'exact-commit'
            if args[3] == 'ls-tree':
                return '\n'.join(files).encode()
            if args[3] == 'show':
                return files[args[4].split(':data/', 1)[1]]
            raise AssertionError(args)
        return patch('import_evidence.subprocess.check_output', side_effect=read)

    def git_files(self):
        return {self.name + '.gz': gzip.compress(self.raw, mtime=0),
                'observation_20261027.jsonl': b'{"observed_at_timezone":"UTC","observed_at_utc":"2026-10-27T01:00:00Z"}\n',
                'ticket_changes_20261027_001.jsonl': b'{"newly_observed_id":true,"ticket_id":"001","observed_at_utc":"2026-10-27T00:00:00Z","after":{"event_id":"event"}}\n',
                'ticket_changes_20261027_1000.jsonl': b'{"newly_observed_id":false}\n'}

    def test_git_gzip_matches_restored_local_parts_and_numbered_logs(self):
        source = self.variants()[-1]
        files = self.git_files()
        output = self.root / 'evidence'
        with self.mock_git(files):
            report = import_evidence(self.root, 'ref', source, output)
        self.assertEqual(report['csv_files_verified'], 1)
        self.assertEqual(report['arrival_evidence_rows'], 1)
        self.assertEqual((output / self.name).read_bytes(), self.raw)
        meta = json.loads((output / 'snapshot_evidence.json').read_text())
        self.assertEqual(meta['csv_hashes'], {self.name: hashlib.sha256(self.raw).hexdigest()})
        self.assertEqual(load_raw(output).ticket_id.tolist(), ['001'])

    def test_git_conflicting_csv_and_archive_are_rejected_before_any_import(self):
        files = self.git_files()
        files[self.name] = b'conflict'
        output = self.root / 'evidence'
        with self.mock_git(files), self.assertRaisesRegex(ValueError, 'representations differ'):
            import_evidence(self.root, 'ref', self.plain, output)
        self.assertFalse(output.exists())

    def test_stale_legacy_log_is_not_double_counted_with_numbered_parts(self):
        files = {'ticket_changes_20261102.jsonl': b'old\n',
                 'ticket_changes_20261102_001.jsonl': b'old\n',
                 'ticket_changes_20261102_1000.jsonl': b'new\n'}
        values = list(change_log_records(files, files.__getitem__))
        self.assertEqual([name for name, _ in values],
                         ['ticket_changes_20261102_001.jsonl', 'ticket_changes_20261102_1000.jsonl'])
        self.assertEqual(b''.join(data for _, data in values), b'old\nnew\n')

    def test_conflicting_legacy_log_is_not_silently_discarded(self):
        files = {'ticket_changes_20261102.jsonl': b'different\n',
                 'ticket_changes_20261102_001.jsonl': b'new\n'}
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            list(change_log_records(files, files.__getitem__))


if __name__ == '__main__':
    unittest.main()
