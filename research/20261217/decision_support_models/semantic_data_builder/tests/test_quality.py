import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quality import quality_report
from schema import unknown


class QualityTest(unittest.TestCase):
    def test_historical_errors_outside_snapshot_do_not_count(self):
        frame = pd.DataFrame([{'text_hash':'a', **unknown('qwen_semantic_compact')},
                              {'text_hash':'old', **unknown('parse_error')}])
        report = quality_report(frame, ['a'])
        self.assertEqual(report['parse_errors'], 0)
        self.assertTrue(report['quality_gate_passed'])

    def test_gate_counts_unique_descriptions_not_ticket_rows(self):
        frame = pd.DataFrame([{'text_hash':'a', **unknown('parse_error')},
                              {'text_hash':'b', **unknown('qwen_semantic_compact')}])
        report = quality_report(frame, ['a']*1000+['b'])
        self.assertEqual(report['unique_descriptions'], 2)
        self.assertEqual(report['parse_error_rate'], .5)
        self.assertFalse(report['quality_gate_passed'])

    def test_missing_features_fail_even_when_known_rows_are_valid(self):
        frame = pd.DataFrame([{'text_hash':'a', **unknown('qwen_semantic_compact')}])
        report = quality_report(frame, ['a', 'missing'])
        self.assertEqual(report['missing_descriptions'], 1)
        self.assertFalse(report['quality_gate_passed'])
