import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration_bundle import SCHEMA,load_bundle,apply_horizon
from probability_paths import PROJECTION_VERSION,project_probability_paths


class CalibrationBundleTests(unittest.TestCase):
    def test_binding_all_horizons_and_explicit_diagnostic_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'model';model.write_bytes(b'frozen')
            path=root/'calibration.json'
            value={'schema':SCHEMA,'status':'diagnostic_not_promoted',
                'base_model_sha256':hashlib.sha256(b'frozen').hexdigest(),
                'projection_version':PROJECTION_VERSION,
                'application_order':'base_temperature_then_bias_then_joint_projection',
                'horizons':{str(h):{'temperature':2.,'class_bias':[0.,.1,0.]} for h in [1,3,5,7]}}
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'not approved'):load_bundle(path,model,[1,3,5,7])
            self.assertEqual(load_bundle(path,model,[1,3,5,7],True)['schema'],SCHEMA)
            with self.assertRaisesRegex(ValueError,'every trained'):load_bundle(path,model,[1,3],True)
            model.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'mismatch'):load_bundle(path,model,[1,3,5,7],True)

    def test_apply_before_joint_projection_preserves_final_constraints(self):
        original=np.random.default_rng(21).dirichlet([1,1,1],size=(100,4))
        before=original.copy()
        transformed=apply_horizon(original.reshape(-1,3),{'temperature':1.5,'class_bias':[.2,0.,-.1]}).reshape(100,4,3)
        final=project_probability_paths(transformed)
        np.testing.assert_array_equal(original,before)
        np.testing.assert_allclose(final.sum(2),1,atol=1e-12)
        self.assertTrue((np.diff(final[:,:,1:],axis=1)>=0).all())

    def test_invalid_parameters_or_non_probabilities_are_rejected(self):
        with self.assertRaises(ValueError):apply_horizon([[.8,.8,.1]],{'temperature':1.,'class_bias':[0.]*3})
        with self.assertRaises(ValueError):apply_horizon([[.8,.1,.1]],{'temperature':0.,'class_bias':[0.]*3})
