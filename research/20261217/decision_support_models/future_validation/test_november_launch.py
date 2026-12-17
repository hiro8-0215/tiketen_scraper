"""Offline fixture tests only: never download, generate semantics or fit models."""
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import github_snapshot_evidence as remote
import import_evidence as importer
import run_november as runner
from stage_cache import file_hash


class RemoteEvidenceTests(unittest.TestCase):
    def test_reader_checks_blob_size_sha_and_pins_read_commands(self):
        commit, data = 'a'*40, b'ticket_id\nx\n'
        entries = {'a_master.csv': {'sha': remote.git_blob_sha(data), 'size': len(data)}}
        calls = []
        reader = remote.GitHubReader(commit, entries, lambda url: calls.append(url) or data)
        self.assertEqual(reader('rev-parse', commit).decode().strip(), commit)
        self.assertEqual(reader('ls-tree', '--name-only', commit+':data'), b'a_master.csv\n')
        self.assertEqual(reader('show', commit+':data/a_master.csv'), data)
        self.assertIn('/'+commit+'/data/a_master.csv', calls[0])
        with self.assertRaises(ValueError): reader('show', 'main:data/a_master.csv')
        with self.assertRaises(ValueError): reader('show', commit+':data/../secret')
        bad = remote.GitHubReader(commit, entries, lambda url: b'corrupted')
        with self.assertRaisesRegex(ValueError, 'size/SHA'): bad('show', commit+':data/a_master.csv')

    def test_auto_search_is_bounded_and_compares_plain_blob_identities(self):
        commits = [{'sha': 'a'*40}, {'sha': 'b'*40}]
        entries = {'a_master.csv': {'sha': 'match', 'size': 2}}
        with patch.object(remote, 'local_blobs', return_value={'a_master.csv': 'match'}), \
             patch.object(remote, 'tree', side_effect=[{'a_master.csv': {'sha': 'wrong'}}, entries]):
            reader = remote.find_reader(Path('fixture'), '2026-11-11', get=lambda _: json.dumps(commits).encode())
            self.assertEqual(reader.commit, 'b'*40)
        with patch.object(remote, 'local_blobs', return_value={'a_master.csv': 'match'}), \
             patch.object(remote, 'tree', return_value={}) as get_tree:
            with self.assertRaisesRegex(ValueError, '一致するGit保存版'):
                remote.find_reader(Path('fixture'), '2026-11-11', get=lambda _: json.dumps(commits).encode(), max_candidates=1)
            self.assertEqual(get_tree.call_count, 1)
        self.assertFalse(remote.could_match({'a_master.csv.gz': {}}, {'a_master.csv': 'sha'}))

    def test_truncated_tree_never_certifies_partial_evidence(self):
        with self.assertRaisesRegex(ValueError, 'truncated'):
            remote.tree('a'*40, get=lambda _: b'{"truncated":true}')

    def test_injected_reader_still_uses_original_csv_and_evidence_gates(self):
        commit = 'c'*40
        csv = b'ticket_id,event_id\nx,e\n'
        observation = (json.dumps({'event_id': 'e', 'observed_at_timezone': 'UTC',
                                  'observed_at_utc': '2026-11-11T01:00:00Z'})+'\n').encode()
        ledger = (json.dumps({'newly_observed_id': True, 'ticket_id': 'x',
                             'observed_at_utc': '2026-11-11T01:00:00Z',
                             'after': {'event_id': 'e', 'price': '10000'}})+'\n').encode()
        blobs = {'a_master.csv': csv, 'observation_20261111.jsonl': observation,
                 'ticket_changes_20261111_001.jsonl': ledger}
        entries = {k: {'size': len(v), 'sha': remote.git_blob_sha(v)} for k, v in blobs.items()}
        def get(url): return blobs[url.rsplit('/', 1)[1]]
        reader = remote.GitHubReader(commit, entries, get)
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            folder = Path(tmp)
            (folder/'a_master.csv').write_bytes(csv)
            report = importer.import_evidence(None, commit, folder, git_reader=reader)
            self.assertEqual(report['csv_files_verified'], 1)
            self.assertEqual(report['arrival_evidence_rows'], 1)
            meta = json.loads((folder/'snapshot_evidence.json').read_text())
            self.assertEqual(meta['commit'], commit)
            self.assertEqual(meta['csv_hashes']['a_master.csv'], hashlib.sha256(csv).hexdigest())
            self.assertEqual((folder/'a_master.csv').read_bytes(), csv)
            (folder/'a_master.csv').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'CSV differs'):
                importer.import_evidence(None, commit, folder, git_reader=reader)

    def test_reuse_requires_same_original_not_merely_a_completed_manifest(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            source, output = Path(tmp)/'source', Path(tmp)/'output'
            output.mkdir(); (output/'snapshot_evidence.json').write_text('{}')
            with patch.object(remote, 'check_target', return_value=({'a': 'old'}, '2026-11-11')), \
                 patch.object(remote, 'canonical_hashes', return_value={'a': 'new'}), \
                 patch.object(remote, 'find_reader') as network:
                with self.assertRaisesRegex(ValueError, '異なります'):
                    remote.prepare_remote(source, output, '2026-11-11')
                network.assert_not_called()


class NovemberLaunchTests(unittest.TestCase):
    def test_standard_actions_only_check_local_training_inputs(self):
        for action in ['prepare', 'train', 'all', 'validate']:
            with self.subTest(action=action), \
                 patch.object(runner, 'workflow_lock', return_value=nullcontext()), \
                 patch.object(runner, 'verify_inputs', side_effect=ValueError('fixture stop')) as verify, \
                 patch.object(runner, 'run_stage') as child, patch('sys.stdout', new_callable=io.StringIO):
                with self.assertRaisesRegex(ValueError, 'fixture stop'):
                    runner.main(['--action', action])
                verify.assert_called_once_with()
                child.assert_not_called()

    def test_available_local_outcomes_still_pass_hash_and_maturity_checks(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            raw = Path(tmp)
            start, end = pd.Timestamp('2026-11-04 09:49:51'), pd.Timestamp('2026-11-11 23:21:03')
            with patch.object(runner, 'RAW_TARGET', raw), \
                 patch.object(runner, 'local_outcome_folder', return_value=raw), \
                 patch.object(runner, 'run_evidence') as attach, \
                 patch.object(runner, 'check_target', side_effect=[({}, start), ({'master': 'same'}, end)]) as verify, \
                 patch.object(runner, 'canonical_hashes', return_value={'master': 'same'}), \
                 patch('sys.stdout', new_callable=io.StringIO):
                self.assertEqual(runner.verify_inputs(True), (str(start), str(end)))
                attach.assert_not_called()
                self.assertEqual(verify.call_count, 2)

    def test_training_does_not_require_any_future_snapshot_evidence(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            with patch.object(runner, 'RAW_TARGET', Path(tmp)), \
                 patch.object(runner, 'local_outcome_folder', return_value=None), \
                 patch.object(runner, 'run_evidence') as attach, \
                 patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-11-04 09:49:51'))) as verify, \
                 patch('sys.stdout', new_callable=io.StringIO):
                self.assertEqual(runner.verify_inputs(False), ('2026-11-04 09:49:51', None))
                verify.assert_called_once_with(runner.TRAIN)
                attach.assert_not_called()

    def test_missing_validation_evidence_never_becomes_fabricated_labels_or_network(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            with patch.object(runner, 'RAW_TARGET', Path(tmp)), \
                 patch.object(runner, 'local_outcome_folder', return_value=None), \
                 patch.object(runner, 'check_target', return_value=({}, pd.Timestamp('2026-11-04'))), \
                 patch.object(runner, 'run_evidence') as attach, patch('sys.stdout', new_callable=io.StringIO):
                with self.assertRaisesRegex(ValueError, '自動接続しません'):
                    runner.verify_inputs(True)
                attach.assert_not_called()

    def test_local_raw_evidence_is_usable_without_creating_a_remote_copy(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            raw = Path(tmp)
            for name in ['snapshot_evidence.json', 'arrival_evidence.jsonl', 'observation_20261111.jsonl']:
                (raw/name).write_text('fixture')
            with patch.object(runner, 'TARGET', raw/'not-created'), patch.object(runner, 'RAW_TARGET', raw):
                self.assertEqual(runner.local_outcome_folder(), raw)

    def test_adding_future_evidence_does_not_change_completed_training_run_key(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            root = Path(tmp)
            with patch.object(runner, 'ARTIFACTS', root), patch.object(runner, 'LATEST', root/'latest.json'), \
                 patch.object(runner, 'ACTIVE', root/'active.json'), patch.object(runner.metadata, 'version', return_value='fixture'):
                first, _ = runner.run_folder({}, '2026-11-04 09:49:51', None)
                second, _ = runner.run_folder({}, '2026-11-04 09:49:51', '2026-11-11 23:21:03')
                self.assertEqual(first, second)

    def test_check_and_view_modes_never_start_children_or_network(self):
        with patch.object(runner, 'run_stage') as run, patch.object(runner, 'atomic_json') as write, \
             patch.object(runner, 'run_evidence') as network, patch('sys.stdout', new_callable=io.StringIO):
            self.assertEqual(runner.main(['--action', 'check']), 0)
            run.assert_not_called(); network.assert_not_called(); write.assert_not_called()

    def test_commands_fix_training_fourth_and_evaluation_eleventh(self):
        train = runner.training_command()
        self.assertIn(str(runner.TRAIN), train)
        self.assertNotIn(str(runner.TARGET), train)
        self.assertIn('2026-11-04', train)
        self.assertIn('--fit-first', train)
        self.assertIn('--prepare-only', runner.training_command(True))
        valid = runner.validation_command(Path('results'), Path('isolated'), True)
        index = valid.index('--horizons')
        self.assertEqual(valid[index+1:index+5], ['1', '3', '5', '7'])
        self.assertIn(str(runner.TARGET), valid)
        self.assertIn('--allow-cutoff-origin', valid)
        self.assertNotIn('--allow-cutoff-origin', runner.validation_command(Path('results'), Path('old')))

    def test_completed_stage_rechecks_output_bytes(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            path = Path(tmp)/'model'; path.write_bytes(b'model')
            stage = {'status': 'completed', 'outputs': {str(path): file_hash(path)}}
            self.assertTrue(runner.stage_complete(stage))
            path.write_bytes(b'changed')
            self.assertFalse(runner.stage_complete(stage))
            self.assertFalse(runner.stage_complete({'status': 'completed', 'outputs': {}}))

    def test_all_trains_before_any_validation_and_stores_local_result_binding(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            folder = Path(tmp); state = {'stages': {}, 'source_time_jst': '2026-11-04', 'outcome_end_jst': '2026-11-11'}
            model = folder/'model'; model.write_bytes(b'fixture, not a real model')
            def outputs(s):
                s['candidate_model_root'] = str(folder/'candidate_models')
                return [model]
            def completed(target):
                return folder/('candidate_models' if target == runner.TRAIN else 'old_models')
            with patch.object(runner, 'workflow_lock', return_value=nullcontext()), \
                 patch.object(runner, 'verify_inputs', return_value=('2026-11-04', '2026-11-11')), \
                 patch.object(runner, 'immutable_guards', return_value={}), \
                 patch.object(runner, 'run_folder', return_value=(folder, state)), \
                 patch.object(runner, 'run_stage') as run, \
                 patch.object(runner, 'trained_outputs', side_effect=outputs), \
                 patch.object(runner, 'completed_model_root', side_effect=completed), \
                 patch.object(runner, 'local_outcome_folder', return_value=runner.TARGET), \
                 patch.object(runner, 'storage_files', return_value=[]), \
                 patch.object(runner, 'validation_outputs', return_value=[model]), \
                 patch.object(runner, 'paired_summary', return_value={'results': {}}), \
                 patch.object(runner, 'display_report'), patch('sys.stdout', new_callable=io.StringIO):
                self.assertEqual(runner.main(['--action', 'all']), 0)
                calls = [call.args[0] for call in run.call_args_list]
                self.assertEqual(len(calls), 3)
                self.assertIn('run_retraining.py', calls[0][4])
                self.assertNotIn('--allow-cutoff-origin', calls[1])
                self.assertIn('--allow-cutoff-origin', calls[2])
                self.assertIn('result_folder', state['stages']['existing'])
                self.assertIn('result_folder', state['stages']['candidate'])

    def test_all_preserves_trained_model_and_marks_missing_validation_pending(self):
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            folder = Path(tmp); state = {'stages': {}}
            model = folder/'model'; model.write_bytes(b'fixture, not a real model')
            def outputs(s):
                s['candidate_model_root'] = str(folder/'models')
                return [model]
            with patch.object(runner, 'workflow_lock', return_value=nullcontext()), \
                 patch.object(runner, 'verify_inputs', return_value=('2026-11-04', None)), \
                 patch.object(runner, 'immutable_guards', return_value={}), \
                 patch.object(runner, 'run_folder', return_value=(folder, state)), \
                 patch.object(runner, 'run_stage') as child, \
                 patch.object(runner, 'trained_outputs', side_effect=outputs), \
                 patch.object(runner, 'local_outcome_folder', return_value=None), \
                 patch.object(runner, 'run_evidence') as network, patch('sys.stdout', new_callable=io.StringIO):
                self.assertEqual(runner.main(['--action', 'all']), 0)
                self.assertEqual(child.call_count, 1)
                network.assert_not_called()
                self.assertTrue(runner.stage_complete(state['stages']['train']))
                self.assertEqual(state['status'], 'trained_validation_pending')
                self.assertNotIn('comparison', state)

    def test_paired_comparison_rejects_different_truth_rows(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'tmp') as tmp:
            folder = Path(tmp); state = {'stages': {}}
            for name, label in [('existing', 0), ('candidate', 1)]:
                output = folder/name; pair = output/'pair'; pair.mkdir(parents=True)
                (output/'manifest.json').write_text(json.dumps({'pairs': [str(pair)]}))
                (output/'strict_report.json').write_text('{}')
                state['stages'][name] = {'result_folder': str(output)}
                pd.DataFrame([{'ticket_id': 't', 'landmark_at': '2026-11-04', 'horizon_days': 1,
                               'true_state': label}]).to_csv(pair/'demand_all.csv', index=False)
            with self.assertRaisesRegex(ValueError, '母集団・正解ラベル'):
                runner.paired_summary(folder, state)

    def test_launches_are_unique_and_no_generic_latest_date(self):
        data = json.loads((runner.ROOT/'.vscode/launch.json').read_text(encoding='utf-8'))
        configs = [r for r in data['configurations'] if r['name'].startswith('[33 11月11日検証]')]
        self.assertEqual(len(configs), 8)
        self.assertEqual(len({r['name'] for r in data['configurations']}), len(data['configurations']))
        self.assertEqual({r['args'][-1] for r in configs}, {'check', 'evidence', 'prepare', 'train', 'validate', 'all', 'progress', 'results'})
        self.assertTrue(all('run_november.py' in r['program'] for r in configs))


if __name__ == '__main__':
    unittest.main()
