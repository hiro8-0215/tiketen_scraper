import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from progress import Progress, atomic_json, process_alive
from stage_cache import StageCache, fingerprint
from stage_process import run_stage


class RuntimeTests(unittest.TestCase):
    def test_atomic_json_retries_transient_windows_lock(self):
        real_replace = os.replace
        error = PermissionError('sharing violation')
        error.winerror = 32
        with tempfile.TemporaryDirectory() as tmp, patch('progress.time.sleep') as sleep:
            path = Path(tmp)/'progress.json'
            atomic_json(path, {'old': True})
            calls = []
            def replace(source, destination):
                calls.append(1)
                if len(calls) < 3:
                    raise error
                return real_replace(source, destination)
            with patch('progress.os.replace', side_effect=replace):
                atomic_json(path, {'new': True})
            self.assertEqual(json.loads(path.read_text()), {'new': True})
            self.assertEqual(sleep.call_count, 2)
            self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_atomic_json_persistent_failure_preserves_old_file(self):
        error = PermissionError('access denied')
        error.winerror = 5
        with tempfile.TemporaryDirectory() as tmp, patch('progress.time.sleep'):
            path = Path(tmp)/'progress.json'
            atomic_json(path, {'old': True})
            with patch('progress.os.replace', side_effect=error) as replace:
                with self.assertRaises(PermissionError):
                    atomic_json(path, {'new': True})
            self.assertEqual(replace.call_count, 8)
            self.assertEqual(json.loads(path.read_text()), {'old': True})
            self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_read_only_process_liveness(self):
        self.assertTrue(process_alive(os.getpid()))
        self.assertIsNone(process_alive(None))
        self.assertIsNone(process_alive(-1))

    def test_progress_counters_eta_and_finish_are_persisted(self):
        clock = [0.]
        with tempfile.TemporaryDirectory() as tmp, patch('progress.time.monotonic', side_effect=lambda:clock[0]), contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)/'progress.json'
            progress = Progress(path)
            progress.phase('labels', 10)
            clock[0] = 5.
            progress.update(5)
            state = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(state['estimated_remaining_seconds'], 5.)
            self.assertEqual(state['done'], 5)
            with self.assertRaises(ValueError): progress.update(4)
            clock[0] = 10.
            progress.update(10)
            progress.finish()
            self.assertEqual(json.loads(path.read_text())['status'], 'completed')
            self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_failed_progress_not_reported_completed(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)/'progress.json'
            progress = Progress(path)
            progress.fail(RuntimeError('failure'))
            self.assertEqual(json.loads(path.read_text())['status'], 'failed')
            progress.fail(KeyboardInterrupt())
            self.assertEqual(json.loads(path.read_text())['status'], 'cancelled')

    def test_subprocess_silence_has_honest_heartbeat_and_exit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            states = []
            run_stage([sys.executable, '-u', '-c', 'import time; time.sleep(.1); print("done")'],
                      root, root/'run.log', states.append, interval=.02)
            log = (root/'run.log').read_text()
            self.assertIn('[HEARTBEAT]', log)
            self.assertIn('NOT completed-row progress', log)
            self.assertIn('done', log)
            self.assertIn('exit=0', log)
            self.assertTrue(states)

    def test_failed_child_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, 'Stage exited with 3'):
                run_stage([sys.executable, '-c', 'raise SystemExit(3)'], root, root/'run.log', interval=.02)

    def test_cancelled_parent_reaps_its_own_test_child(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            children = []
            import stage_process
            real_popen = stage_process.subprocess.Popen
            def launch(*a, **kw):
                child = real_popen(*a, **kw)
                children.append(child)
                return child
            def cancel(value): raise KeyboardInterrupt()
            with patch('stage_process.subprocess.Popen', side_effect=launch):
                with self.assertRaises(KeyboardInterrupt):
                    run_stage([sys.executable, '-c', 'import time; time.sleep(10)'], root, root/'run.log', cancel, interval=.02)
            self.assertIsNotNone(children[0].poll())

    def test_cache_restores_only_verified_completed_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'source.csv'; source.write_text('complete')
            cache = StageCache(root/'cache')
            key = fingerprint('demand', {'input': 'a', 'model': 'b'})
            target = root/'next/source.csv'
            self.assertFalse(cache.restore(key, [target]))
            cache.store(key, [source])
            self.assertTrue(cache.restore(key, [target]))
            self.assertEqual(source.read_bytes(), target.read_bytes())
            self.assertFalse(cache.restore(fingerprint('demand', {'input':'changed', 'model':'b'}), [target]))
            (root/'cache'/key/'source.csv').write_text('corrupt')
            self.assertFalse(cache.restore(key, [target]))

    def test_cache_never_accepts_partial_or_legacy_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'cache/key'; folder.mkdir(parents=True)
            (folder/'source.csv').write_text('partial')
            self.assertFalse(StageCache(root/'cache').restore('key', [root/'source.csv']))


if __name__ == '__main__': unittest.main()
