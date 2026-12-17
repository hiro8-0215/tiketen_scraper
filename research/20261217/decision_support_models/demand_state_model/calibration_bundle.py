"""Explicit opt-in calibrated predictions bound to one frozen base model.

No fitting, model selection or outcome labels are used during inference.
Research candidates are never enabled implicitly.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from probability_paths import PROJECTION_VERSION

SCHEMA = 'demand_oof_calibration_v1'


def model_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def load_bundle(path, model_path, horizons, allow_diagnostic=False):
    bundle = json.loads(Path(path).read_text(encoding='utf-8'))
    if (bundle.get('schema') != SCHEMA or bundle.get('base_model_sha256') != model_sha256(model_path)
            or bundle.get('projection_version') != PROJECTION_VERSION
            or bundle.get('application_order') != 'base_temperature_then_bias_then_joint_projection'):
        raise ValueError('Calibration schema/model/projection contract mismatch')
    if bundle.get('status') != 'approved' and not allow_diagnostic:
        raise ValueError('Diagnostic calibration is not approved; explicitly allow diagnostic use')
    if set(bundle.get('horizons', {})) != set(map(str, horizons)):
        raise ValueError('Calibration must contain every trained horizon before joint projection')
    return bundle


def apply_horizon(probabilities, parameters):
    p = np.asarray(probabilities, dtype=float)
    temperature = float(parameters['temperature'])
    bias = np.asarray(parameters['class_bias'], dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1),1,atol=1e-7,rtol=0)
            or temperature <= 0 or not np.isfinite(temperature)
            or bias.shape != (3,) or not np.isfinite(bias).all()):
        raise ValueError('Invalid calibrated demand probabilities/parameters')
    return softmax(np.log(np.clip(p,1e-12,1))/temperature+bias,axis=1)
