"""Storage conversion must not multiply descriptions or create manifest artists."""
import gzip
from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_loader import load_descriptions
from drive_backup_parts import prepare_uploads


class SemanticStorageTests(unittest.TestCase):
    def test_descriptions_and_ticket_count_match_all_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plain, parts, zipped = [root / name for name in ['plain', 'parts', 'gzip']]
            plain.mkdir(); zipped.mkdir()
            path = plain / 'snow-man_master.csv'
            raw = 'ticket_id,raw_description\nabc,"日本語\n座席"\ndef,他の説明\n'.encode()
            path.write_bytes(raw)
            prepare_uploads([path], parts, upload_limit=60)
            (zipped / (path.name + '.gz')).write_bytes(gzip.compress(raw, mtime=0))
            expected, rows = load_descriptions(plain)
            for folder in [parts, zipped]:
                actual, count = load_descriptions(folder)
                pd.testing.assert_frame_equal(expected, actual)
                self.assertEqual(count, rows)


if __name__ == '__main__':
    unittest.main()
