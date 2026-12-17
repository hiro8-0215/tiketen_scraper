import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import snapshot_inputs


class ReadonlyEvidenceStagingTests(unittest.TestCase):
    def test_link_preserves_bytes_and_unlinking_stage_preserves_original(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, staged = root / 'original.jsonl', root / 'staged.jsonl'
            data = (json.dumps({'description': '座席\u2028説明'}, ensure_ascii=False) + '\n').encode('utf-8')
            source.write_bytes(data)
            snapshot_inputs.stage_readonly_evidence(source, staged)
            self.assertTrue(os.path.samefile(source, staged))
            self.assertEqual(staged.read_bytes(), data)
            staged.unlink()
            self.assertEqual(source.read_bytes(), data)

    def test_cross_volume_or_unsupported_link_falls_back_to_exact_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, staged = root / 'original.jsonl', root / 'staged.jsonl'
            source.write_bytes(b'{"ticket_id":"a"}\n')
            with patch.object(snapshot_inputs.os, 'link', side_effect=OSError('cross volume')):
                snapshot_inputs.stage_readonly_evidence(source, staged)
            self.assertFalse(os.path.samefile(source, staged))
            self.assertEqual(staged.read_bytes(), source.read_bytes())

    def test_existing_destination_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, staged = root / 'original.jsonl', root / 'staged.jsonl'
            source.write_bytes(b'original')
            staged.write_bytes(b'existing')
            with self.assertRaises(FileExistsError):
                snapshot_inputs.stage_readonly_evidence(source, staged)
            self.assertEqual(staged.read_bytes(), b'existing')

    def test_launch_explicitly_pins_validation_pair_and_completed_training(self):
        root = Path(__file__).resolve().parents[2]
        configurations = json.loads((root / '.vscode/launch.json').read_text(encoding='utf-8'))['configurations']
        selected = [item for item in configurations if item['name'].startswith('[30 ') and '--source-dir' in item.get('args', [])]
        self.assertEqual(len(selected), 2)
        for item in selected:
            args = item['args']
            self.assertTrue(args[args.index('--source-dir') + 1].endswith('/data_10_27'))
            self.assertTrue(args[args.index('--data-dir') + 1].endswith('/data_11_4'))
            self.assertTrue(args[args.index('--retraining-target') + 1].endswith('/data_10_15_verified'))
            self.assertEqual(args[args.index('--horizons') + 1:], ['1', '3', '5', '7'])


if __name__ == '__main__':
    unittest.main()
