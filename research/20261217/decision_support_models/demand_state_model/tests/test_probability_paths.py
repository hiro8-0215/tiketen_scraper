import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probability_paths import project_probability_paths
from modeling import enforce_monotonic_horizons, enforce_monotonic_wide


class ProbabilityPathTests(unittest.TestCase):
    def test_crossing_risks_counterexample_preserves_feasible_active_probability(self):
        x = np.array([[[.1, .8, .1], [.1, .1, .8]]])
        out = project_probability_paths(x)
        np.testing.assert_allclose(out, [[[.1, .45, .45], [.1, .45, .45]]], atol=1e-9)

    def test_valid_paths_are_unchanged_and_idempotent(self):
        x = np.array([[[1., 0., 0.], [.8, .1, .1], [.4, .4, .2], [0., .7, .3]]])
        out = project_probability_paths(x)
        np.testing.assert_allclose(out, x, atol=1e-10)
        np.testing.assert_allclose(project_probability_paths(out), out, atol=1e-10)

    def test_nearly_flat_competing_risks_solve_without_iteration_stall(self):
        x = np.array([[[.1000000000,.899,.001], [.1000000001,.001,.8989999999],
                       [.1000000000,.8,.1], [.1000000010,.3,.599999999]]])
        out = project_probability_paths(x)
        np.testing.assert_allclose(out.sum(-1), 1, atol=1e-12)
        self.assertTrue((np.diff(out[:,:,1:],axis=1) >= 0).all())
        np.testing.assert_allclose(project_probability_paths(out), out, atol=1e-10)

    def test_random_paths_are_monotone_and_on_the_simplex(self):
        x = np.random.default_rng(42).dirichlet([.4, .4, .4], size=(300, 4))
        out = project_probability_paths(x)
        self.assertGreaterEqual(out.min(), 0)
        np.testing.assert_allclose(out.sum(axis=-1), 1, atol=1e-12)
        self.assertGreaterEqual(np.diff(out[:, :, 1:], axis=1).min(), -1e-9)
        self.assertLessEqual(np.diff(out[:, :, 0], axis=1).max(), 1e-9)

    def test_projection_matches_independent_small_quadratic_program(self):
        x = np.array([[[.05, .90, .05], [.05, .05, .90], [.70, .15, .15]]])
        out = project_probability_paths(x)[0]
        def constraints(z):
            z = z.reshape(3, 3)
            return np.diff(z[:, 1:], axis=0).ravel()
        fit = minimize(lambda z: np.square(z.reshape(3, 3) - x[0]).sum(),
                       np.tile([.4, .3, .3], 3), bounds=[(0, 1)] * 9,
                       constraints=[{'type': 'eq', 'fun': lambda z: z.reshape(3, 3).sum(1)-1},
                                    {'type': 'eq', 'fun': lambda z: z.reshape(3, 3)[:,0]-(1-(.95+.95+.30)/3)},
                                    {'type': 'ineq', 'fun': constraints}],
                       method='SLSQP', options={'ftol': 1e-12, 'maxiter': 500})
        self.assertTrue(fit.success)
        np.testing.assert_allclose(out, fit.x.reshape(3, 3), atol=1e-6)

    def test_long_and_wide_agree_with_shuffled_rows(self):
        paths = np.random.default_rng(3).dirichlet([1, 1, 1], size=(2, 4))
        horizons = [1, 3, 5, 7]
        rows = [dict(ticket_id=str(t), landmark_at='2026-10-27', horizon_days=h,
                     **dict(zip(['p_active', 'p_sold', 'p_deleted'], paths[t, i])))
                for t in range(2) for i, h in enumerate(horizons)]
        long = enforce_monotonic_horizons(pd.DataFrame(rows).sample(frac=1, random_state=1))
        wide = pd.DataFrame([{f'p_{state}_{h}d': paths[t, i, j]
                              for i, h in enumerate(horizons)
                              for j, state in enumerate(['active', 'sold', 'deleted'])}
                             for t in range(2)])
        wide = enforce_monotonic_wide(wide, list(reversed(horizons)))
        for t in range(2):
            for h in horizons:
                a = long[(long.ticket_id == str(t)) & (long.horizon_days == h)].iloc[0]
                np.testing.assert_allclose(a[['p_active','p_sold','p_deleted']].to_numpy(float),
                    wide.loc[t, [f'p_{s}_{h}d' for s in ['active','sold','deleted']]].to_numpy(float))

    def test_invalid_and_duplicate_inputs_fail_closed(self):
        for values in [np.full((1, 4, 3), np.nan), np.ones((1, 4, 3)),
                       np.array([[[1.2, -.2, 0.]]])]:
            with self.assertRaises(ValueError):
                project_probability_paths(values)
        with self.assertRaises(RuntimeError):
            project_probability_paths(np.array([[[.1,.8,.1],[.1,.1,.8]]]), max_faces=0)
        f = pd.DataFrame([dict(ticket_id='x',landmark_at='2026-10-27',horizon_days=1,
                               p_active=.8,p_sold=.1,p_deleted=.1)] * 2)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            enforce_monotonic_horizons(f)


if __name__ == '__main__':
    unittest.main()
