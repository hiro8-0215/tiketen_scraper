"""Report Model18 dependency failures before opening data or loading models."""
import importlib
import importlib.util
import sys


CPU_PACKAGES = {
    'joblib': 'joblib', 'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy',
    'sklearn': 'scikit-learn', 'lightgbm': 'lightgbm', 'catboost': 'catboost',
}
GPU_PACKAGES = ('torch', 'transformers', 'accelerate', 'bitsandbytes', 'tqdm')


def check_runtime(*, gpu=False, import_cpu=False):
    packages = (*CPU_PACKAGES, *GPU_PACKAGES) if gpu else tuple(CPU_PACKAGES)
    missing = [module for module in packages if importlib.util.find_spec(module) is None]
    if missing:
        cpu = [CPU_PACKAGES[module] for module in missing if module in CPU_PACKAGES]
        lines = [f'Model18: 必須モジュールがありません: {", ".join(missing)}',
                 f'実行したPython: {sys.executable}']
        if sys.flags.no_site:
            lines.append('起動時に -S が指定され、インストール済みライブラリの読み込みが無効です。-S を外してください。')
        elif cpu:
            lines.append('同じPythonに不足分だけ入れる場合（PowerShell）:')
            lines.append(f'& "{sys.executable}" -m pip install {" ".join(cpu)}')
        if any(module in GPU_PACKAGES for module in missing):
            lines.append('GPU準備には既存のCUDA対応PyTorch環境を使用してください。')
        raise SystemExit('\n'.join(lines))

    report = {'python': sys.executable, 'cpu_modules_found': list(CPU_PACKAGES)}
    if import_cpu:
        try:
            report['joblib_file'] = str(importlib.import_module('joblib').__file__)
            for module in CPU_PACKAGES:
                importlib.import_module(module)
            if gpu:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

                for module in ('accelerate', 'bitsandbytes', 'tqdm'):
                    importlib.import_module(module)
                report.update(torch=str(torch.__version__), cuda_available=torch.cuda.is_available())
                if report['cuda_available']:
                    report['cuda_device'] = torch.cuda.get_device_name(0)
                else:
                    raise SystemExit(f'Model18: CUDA GPUを認識できません。Python: {sys.executable}; torch: {torch.__version__}')
        except (ImportError, OSError, RuntimeError) as exc:
            raise SystemExit(f'Model18: 依存関係の読み込みに失敗しました。Python: {sys.executable}\n{exc}') from None
    return report
