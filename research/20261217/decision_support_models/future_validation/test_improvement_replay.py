import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from replay_improvements import (compare_predictions, legacy_projection,
                                 assert_unchanged_alternatives, verify_hashes)
from compare_validation_runs import compare_runs
from run import sha
from snapshot_worker import project_and_select
from decision_support_models.demand_state_model.probability_paths import project_probability_paths


class ReplayTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(ticket_id='t', landmark_at='2026-10-27', horizon_days=h,
            event_id='e', price=10000, horizon_complete=True, true_state=0,
            p_active=.1, p_sold=sold, p_deleted=deleted)
            for h, sold, deleted in [(1,.8,.1),(3,.1,.8)]])

    def test_reconstruction_proves_same_model_and_reports_monotonic_fix(self):
        raw=self.fixture(); old=legacy_projection(raw)
        new=raw.assign(p_sold=.45,p_deleted=.45)
        result=compare_predictions(old,raw,new)
        self.assertLess(result['legacy_reconstruction_max_error'],1e-12)
        self.assertEqual(result['nonmonotonic_ticket_paths']['before']['p_sold'],1)
        self.assertEqual(result['nonmonotonic_ticket_paths']['after']['p_sold'],0)
        changed=raw.copy(); changed.loc[0,'p_sold']=.7
        with self.assertRaisesRegex(ValueError,'reconstruct'):
            compare_predictions(old,changed,new)

    def test_requested_evaluation_horizons_do_not_change_joint_prediction(self):
        raw=self.fixture()
        def projector(frame):
            result=frame.copy()
            result[['p_active','p_sold','p_deleted']]=project_probability_paths(
                frame[['p_active','p_sold','p_deleted']].to_numpy()[None,:,:])[0]
            return result
        full=project_and_select(raw,projector)
        selected=project_and_select(raw,projector,[1])
        pd.testing.assert_frame_equal(selected,full[full.horizon_days.eq(1)])
        self.assertAlmostEqual(selected.iloc[0].p_sold,.45)

    def test_different_labels_or_population_are_not_comparable(self):
        raw=self.fixture(); old=legacy_projection(raw)
        changed=raw.copy(); changed.loc[0,'true_state']=1
        with self.assertRaisesRegex(ValueError,'labels'):
            compare_predictions(old,raw,changed)
        with self.assertRaisesRegex(ValueError,'population'):
            compare_predictions(old,raw,raw.iloc[:1])

    def test_alternative_timing_columns_do_not_allow_probability_changes(self):
        old=self.fixture().drop(columns=['p_active','p_sold','p_deleted']).assign(p_alternative=.7)
        new=old.assign(first_alternative_observed_at='2026-10-28')
        assert_unchanged_alternatives(old,new)
        new.loc[0,'p_alternative']=.8
        with self.assertRaises(AssertionError):
            assert_unchanged_alternatives(old,new)

    def test_hash_guard_rejects_modified_frozen_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input';path.write_text('original')
            guards={str(path):sha(path)};verify_hashes(guards)
            path.write_text('modified')
            with self.assertRaisesRegex(ValueError,'changed'):
                verify_hashes(guards)

    def test_calibration_run_combination_rejects_duplicates_versions_and_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders=[Path(tmp)/str(i) for i in range(2)]
            for folder in folders:
                folder.mkdir()
                (folder/'manifest.json').write_text(json.dumps({'status':'completed',
                    'model_hashes':{'frozen':'hash'}, 'probability_projection_version':'v1'}))
                f=self.fixture().assign(true_alternative=0,p_alternative=.2)
                for kind in ['demand','alternative']:
                    f.to_csv(folder/(kind+'_predictions.csv'),index=False)
            result=compare_runs(folders[:1])
            self.assertEqual(result['models']['demand']['1']['status'],'insufficient_evidence')
            with self.assertRaisesRegex(ValueError,'Repeated'):
                compare_runs(folders)
            (folders[1]/'manifest.json').write_text(json.dumps({'status':'completed','model_hashes':{'x':'y'}}))
            with self.assertRaisesRegex(ValueError,'different'):
                compare_runs(folders)
            with self.assertRaisesRegex(ValueError,'Legacy'):
                compare_runs(folders[1:])
