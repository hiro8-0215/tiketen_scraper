import json
from pathlib import Path
import tempfile
import unittest
import joblib
import pandas as pd
from unittest.mock import patch
from observed_training import audit_frame, file_hash, load_observed_frame, require_observed_training
from config import MODEL_DIR, HORIZONS_DAYS
from features import feature_columns


KIND='demand' if MODEL_DIR.name=='demand_state_model' else 'alternative'
PREFIX='state' if KIND=='demand' else 'alternative'
CLASSES=[0,1,2] if KIND=='demand' else [0,1]


def fixture():
    n=len(CLASSES)
    f=pd.DataFrame({'ticket_id':[str(i) for i in range(n)],
        'duplicate_group':[str(i) for i in range(n)],
        'landmark_at':[pd.Timestamp('2026-09-27')]*n})
    for h in HORIZONS_DAYS: f[f'{PREFIX}_{h}d']=CLASSES
    f.attrs={'schema':'observed_cohort_v1','no_daily_backfill':True,
             'labels_fully_matured_only':True,'observation_cutoff':'2026-10-05'}
    return f


class ObservedTrainingTests(unittest.TestCase):
    def test_one_date_does_not_become_many_cv_samples(self):
        report=audit_frame(fixture(),KIND)
        self.assertFalse(report['ok'])
        self.assertEqual(report['horizons']['1']['independent_prediction_days'],1)

    def test_modern_daily_backfill_rejected_but_archive_unchanged(self):
        modern=pd.DataFrame({'observation_state':['active','absent_unknown']})
        before=modern.copy()
        with self.assertRaisesRegex(RuntimeError,'backfilled'):
            require_observed_training(modern)
        pd.testing.assert_frame_equal(modern,before)
        require_observed_training(pd.DataFrame({'status':['listing','sold']}))
        require_observed_training(pd.DataFrame({'observation_state':['',None]}))

    def write_frame(self,path,f,guards=None):
        joblib.dump(f,path)
        path.with_suffix('.manifest.json').write_text(json.dumps({
            'schema':'observed_cohort_v1','kind':KIND,'frame_sha256':file_hash(path),
            'input_hashes':guards or {}}),encoding='utf-8')

    def test_not_ready_is_fatal_before_fit_and_hash_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frame.joblib'
            self.write_frame(path,fixture())
            with patch('train._fit_frame') as fit:
                from train import train
                with self.assertRaisesRegex(RuntimeError,'not ready'):
                    train(observed_frame=path)
                fit.assert_not_called()
            _,_,_,report=load_observed_frame(path,require_ready=False)
            self.assertFalse(report['ok'])
            path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                load_observed_frame(path,require_ready=False)

    def test_immature_labels_and_mutated_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frame.joblib'
            f=fixture()
            f.attrs['observation_cutoff']='2026-09-28'
            self.write_frame(path,f)
            with self.assertRaisesRegex(ValueError,'Immature'):
                load_observed_frame(path,require_ready=False)
            source=Path(tmp)/'input.csv';source.write_text('original')
            self.write_frame(path,fixture(),{str(source):file_hash(source)})
            source.write_text('changed')
            with self.assertRaisesRegex(ValueError,'input changed'):
                load_observed_frame(path,require_ready=False)

    def test_valid_independent_cohorts_pass_without_running_training(self):
        rows=[]
        for day in [0,10,20,30,40,50]:
            for label in CLASSES:
                for i in range(50):
                    key=f'{day}-{label}-{i}'
                    row={'ticket_id':key,'duplicate_group':key,
                         'landmark_at':pd.Timestamp('2026-01-01')+pd.Timedelta(days=day)}
                    for h in HORIZONS_DAYS: row[f'{PREFIX}_{h}d']=label
                    rows.append(row)
        f=pd.DataFrame(rows)
        self.assertTrue(audit_frame(f,KIND)['ok'])

    def test_live_master_update_does_not_change_frozen_training_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frame.joblib'
            live=Path(tmp)/'master.csv'; live.write_text('old manual')
            frozen=Path(tmp)/'frozen_master.csv'; frozen.write_bytes(live.read_bytes())
            self.write_frame(path,fixture(),{str(frozen):file_hash(frozen)})
            meta_path=path.with_suffix('.manifest.json')
            meta=json.loads(meta_path.read_text())
            meta['original_input_hashes']={str(live):file_hash(live)}
            meta_path.write_text(json.dumps(meta),encoding='utf-8')
            live.write_text('new manual')
            # The frame already contains the old values, not the live master.
            load_observed_frame(path,require_ready=False)
            frozen.write_text('tampered frozen data')
            with self.assertRaisesRegex(ValueError,'input changed'):
                load_observed_frame(path,require_ready=False)

    def test_targets_are_not_selected_features(self):
        f=fixture()
        f['price']=range(100,100+len(f))
        f['potential_savings_1d']=range(len(f))
        numeric,categorical=feature_columns(f)
        self.assertFalse(any(c.startswith(PREFIX+'_') for c in numeric+categorical))
        if KIND=='alternative':
            self.assertNotIn('potential_savings_1d',numeric)

    def test_missing_five_day_labels_are_not_accepted_as_complete(self):
        report = audit_frame(fixture().drop(columns=f'{PREFIX}_5d'), KIND)
        self.assertFalse(report['ok'])
        self.assertEqual(report['horizons']['5']['reason'], 'Missing target column')


if __name__=='__main__':unittest.main()

