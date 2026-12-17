import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import workflow


class SemanticPreparationTests(unittest.TestCase):
    def test_seed_keeps_priority_and_reuses_success_from_second_cache(self):
        args = SimpleNamespace(cutoff=None, retry_failed=False)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / 'model18.json'
            def write(version, data):
                workflow.write_json(root / f'hybrid_AI_model{version}/artifacts/semantic_features.json', data)
            write(17, {'ready': {'semantic_available':1, 'source':17}, 'retry': {'semantic_available':0}})
            write(15, {'ready': {'semantic_available':1, 'source':15}, 'retry': {'semantic_available':1, 'source':15}})
            with patch.object(workflow, 'SEMANTIC_FEATURES_FILE', target), patch.object(workflow, 'ROOT', root), \
                 patch.object(workflow.subprocess, 'run'):
                workflow.prepare(args)
                seeded = workflow.read_json(target)
                write(16, {'new': {'semantic_available':1}})
                workflow.prepare(args)
                self.assertEqual(workflow.read_json(target), seeded)
        self.assertEqual(seeded['ready']['source'], 17)
        self.assertEqual(seeded['retry']['source'], 15)

    def test_preparation_forwards_the_comparison_window_and_reference(self):
        args = SimpleNamespace(cutoff='2026-10-27', end='2026-11-11', reference='current', retry_failed=True)
        with tempfile.TemporaryDirectory() as folder, patch.object(workflow, 'SEMANTIC_FEATURES_FILE', Path(folder) / 'cache.json'), \
             patch.object(workflow, 'ROOT', Path(folder)), patch.object(workflow.subprocess, 'run') as run:
            workflow.prepare(args)
            command = run.call_args.args[0]
        self.assertEqual(command[3:], ['--cutoff', '2026-10-27', '--reference', 'current', '--end', '2026-11-11', '--retry-failed'])

    def test_preparation_reuses_exact_comparison_rows(self):
        args = SimpleNamespace(reference='current')
        train = pd.DataFrame({'raw_description': ['train only']})
        future = pd.DataFrame({'raw_description': ['evaluation only']})
        with patch.object(workflow, 'reference', return_value='reference'), \
             patch.object(workflow, 'split_inputs', return_value=(None, train, future, 'cutoff', 'end', {})) as split:
            rows = workflow.comparison_preparation_rows(args)
        split.assert_called_once_with(args, 'reference')
        self.assertEqual(rows.raw_description.tolist(), ['train only', 'evaluation only'])

    def test_missing_cache_reports_required_count_and_preparation_launch(self):
        errors = workflow.semantic_errors({'required_descriptions':50, 'missing_descriptions':12,
                                            'cached_unavailable_descriptions':0})
        self.assertEqual(len(errors), 1)
        self.assertIn('12 / 50', errors[0])
        self.assertIn('[1 準備]', errors[0])
