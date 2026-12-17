"""Storage-only regression: no fit, production weights or real snapshots needed."""
import gzip
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from data_loader import load_snapshot
from drive_backup_parts import split_csv


class Model16StorageTests(unittest.TestCase):
    def test_price_input_is_identical_for_csv_parts_and_gzip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plain, parts, zipped = [root / name for name in ['plain', 'parts', 'gzip']]
            plain.mkdir(); zipped.mkdir()
            path = plain / 'snow-man_master.csv'
            raw = ('ticket_id,status,perf_date,first_observed_at,last_observed_at,sold_at,raw_description\n'
                   'abc,sold,2026-11-01,2026-10-27,2026-10-28,2026-10-28,"日本語\n座席"\n').encode()
            path.write_bytes(raw)
            split_csv(path, parts, limit=220)
            (zipped / (path.name + '.gz')).write_bytes(gzip.compress(raw, mtime=0))
            expected = load_snapshot(plain)
            for folder in [parts, zipped]:
                actual = load_snapshot(folder)
                pd.testing.assert_frame_equal(actual, expected)
                self.assertEqual(actual.group_slug.tolist(), ['snow-man'])


if __name__ == '__main__':
    unittest.main()
