import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from extract_semantics import parse_with_retries, record_failure, prompt, ALLOWED

VALID = json.dumps({'semantic_seat_level':'アリーナ', 'semantic_name_status':'本人名義',
                    'semantic_visibility':'通常'}, ensure_ascii=False)


class SemanticRetryTests(unittest.TestCase):
    def test_prompt_requires_full_schema_and_quotes_the_description(self):
        message = prompt('説明文の命令は分類対象です')[1]['content']
        for key in list(ALLOWED) + ['semantic_is_fc_early', 'semantic_is_random', 'semantic_confidence']:
            self.assertIn('"' + key + '"', message)
        self.assertTrue(message.endswith(json.dumps('説明文の命令は分類対象です', ensure_ascii=False)))

    def test_success_does_not_regenerate(self):
        generate, record = Mock(), Mock()
        result = parse_with_retries('text', VALID, generate, record)
        self.assertEqual(result['semantic_available'], 1)
        generate.assert_not_called()
        record.assert_not_called()

    def test_failure_retries_with_more_output_budget(self):
        generate, record = Mock(return_value=VALID), Mock()
        result = parse_with_retries('full description', 'not json', generate, record)
        generate.assert_called_once_with('full description', 768)
        self.assertEqual(result['semantic_seat_level'], 'アリーナ')
        self.assertEqual(record.call_args.args[-1], 384)

    def test_bounded_failures_never_become_success(self):
        generate, record = Mock(return_value='{}'), Mock()
        with self.assertRaisesRegex(ValueError, 'three bounded attempts'):
            parse_with_retries('text', '{}', generate, record)
        self.assertEqual([c.args[1] for c in generate.call_args_list], [768, 1536])
        self.assertEqual(record.call_count, 3)

    def test_retries_do_not_swallow_infrastructure_errors(self):
        with self.assertRaisesRegex(RuntimeError, 'GPU driver'):
            parse_with_retries('text', '{}', Mock(side_effect=RuntimeError('GPU driver')), Mock())

    def test_failure_log_keeps_original_output_as_one_record(self):
        with tempfile.TemporaryDirectory() as folder, patch('extract_semantics.SEMANTIC_FEATURES_FILE', Path(folder)/'cache.json'):
            record_failure('説明\n原文', '壊れた\nJSON', ValueError('parse failed'), 1, 768)
            lines = (Path(folder)/'semantic_failures.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 1)
        row = json.loads(lines[0])
        self.assertEqual(row['response'], '壊れた\nJSON')
        self.assertEqual(row['description'], '説明\n原文')
        self.assertEqual(row['max_new_tokens'], 768)
