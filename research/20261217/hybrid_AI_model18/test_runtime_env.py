import unittest
from unittest.mock import patch

from runtime_env import check_runtime


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_missing_joblib_reports_python_and_pip_target(self):
        with patch('runtime_env.importlib.util.find_spec', side_effect=lambda name: None if name == 'joblib' else object()):
            with self.assertRaisesRegex(SystemExit, r'(?s)joblib.*実行したPython:.*-m pip install joblib'):
                check_runtime()

    def test_cpu_and_qwen_requirements_are_separate(self):
        with patch('runtime_env.importlib.util.find_spec', side_effect=lambda name: None if name == 'torch' else object()):
            self.assertIn('joblib', check_runtime()['cpu_modules_found'])
            with self.assertRaisesRegex(SystemExit, 'torch'):
                check_runtime(gpu=True)

    def test_no_site_points_to_startup_flag(self):
        with patch('runtime_env.importlib.util.find_spec', return_value=None), patch('runtime_env.sys.flags') as flags:
            flags.no_site = True
            with self.assertRaisesRegex(SystemExit, '-S を外してください'):
                check_runtime()
