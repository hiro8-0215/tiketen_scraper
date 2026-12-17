import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_snapshot_evidence as entry


class PrepareSnapshotEvidenceTests(unittest.TestCase):
    def test_original_folder_is_never_output(self):
        with tempfile.TemporaryDirectory(dir=entry.ROOT / 'tmp') as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, '原本'):
                entry.prepare(folder, folder, folder, 'ref')

    def test_different_existing_output_is_not_replaced(self):
        with tempfile.TemporaryDirectory(dir=entry.ROOT / 'tmp') as tmp:
            source, output = Path(tmp) / 'source', Path(tmp) / 'output'
            source.mkdir(); output.mkdir()
            (source / 'a_master.csv').write_bytes(b'new')
            (output / 'a_master.csv').write_bytes(b'old')
            with patch.object(entry, 'import_evidence') as attach:
                with self.assertRaisesRegex(ValueError, 'refusing overwrite'):
                    entry.prepare(source, output, source, 'ref')
                attach.assert_not_called()
            self.assertEqual((output / 'a_master.csv').read_bytes(), b'old')

    def test_restore_then_exact_evidence_check_never_fits(self):
        with tempfile.TemporaryDirectory(dir=entry.ROOT / 'tmp') as tmp:
            source, output = Path(tmp) / 'source', Path(tmp) / 'output'
            source.mkdir()
            (source / 'a_master.csv').write_bytes(b'ticket_id\na\n')
            before = hashlib.sha256((source / 'a_master.csv').read_bytes()).hexdigest()
            with patch.object(entry, 'import_evidence', return_value={'commit': 'exact'}) as attach, \
                    patch.object(entry, 'check_target', return_value=({}, '2026-10-15')):
                report = entry.prepare(source, output, source, 'exact')
                attach.assert_called_once_with(source, 'exact', output)
            self.assertFalse(report['training_executed'])
            self.assertFalse(report['original_csv_modified'])
            self.assertEqual(hashlib.sha256((source / 'a_master.csv').read_bytes()).hexdigest(), before)


if __name__ == '__main__':
    unittest.main()
