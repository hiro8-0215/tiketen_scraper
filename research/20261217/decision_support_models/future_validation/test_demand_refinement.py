import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from demand_refinement_metrics import ranking_at_fraction, group_diagnostics, validate_predictions
from demand_refinement_worker import excluded_calibration_groups, verify_legacy_reconstruction, historical_prior_weights, fit_bundle
from replay_improvements import legacy_projection
from probability_calibration import fit_calibration, apply_calibration


class DemandRefinementTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([{'ticket_id':str(i),'landmark_at':pd.Timestamp('2026-10-27'),
            'horizon_days':1,'horizon_complete':True,'event_id':'e','p_sold':.9-i*.08,
            'p_active':.1+i*.08,'p_deleted':0.,'true_state':-1 if i==0 else 1 if i==1 else 0}
            for i in range(10)])

    def test_top_budget_selects_before_unknown_labels_are_filtered(self):
        frame=self.frame();before=frame.copy()
        result=ranking_at_fraction(frame,.2)
        self.assertEqual(result['selected_rows'],2)
        self.assertEqual(result['selected_unknown_rows'],1)
        self.assertEqual(result['selected_observed_sold_rows'],1)
        self.assertEqual(result['observed_precision'],1.)
        self.assertEqual(result['precision_lower_bound_all_selected'],.5)
        self.assertEqual(result['precision_upper_bound_all_selected'],1.)
        pd.testing.assert_frame_equal(frame,before)

    def test_tie_and_multiple_origin_budgets_are_explicit(self):
        frame=self.frame().assign(p_sold=.2,p_active=.8)
        other=frame.assign(landmark_at=pd.Timestamp('2026-11-01'))
        result=ranking_at_fraction(pd.concat([frame,other]),.1)
        self.assertEqual(result['selected_rows'],2)
        self.assertEqual(result['selected_labelled_rows'],0)
        self.assertIsNone(result['observed_precision'])
        self.assertEqual(result['budgets'][0]['boundary_tied_rows'],10)

    def test_duplicates_or_invalid_probabilities_are_rejected(self):
        with self.assertRaises(ValueError):validate_predictions(pd.concat([self.frame(),self.frame()]))
        with self.assertRaises(ValueError):validate_predictions(self.frame().assign(p_sold=2.))
        with self.assertRaises(ValueError):validate_predictions(self.frame().assign(true_state=3))

    def test_group_diagnostics_keep_small_samples_and_unknowns(self):
        result=group_diagnostics(self.frame())['event_id'][0]
        self.assertTrue(result['small_sample'])
        self.assertEqual(result['prediction_rows'],10)
        self.assertEqual(result['unknown_rows'],1)
        self.assertEqual(result['observed_sold_rows'],1)
        large=pd.concat([self.frame().assign(ticket_id=lambda f:f.ticket_id+'-'+str(i))
                         for i in range(8)],ignore_index=True)
        json.dumps(group_diagnostics(large))

    def test_identity_text_exclusion_does_not_depend_on_future_labels(self):
        history=pd.DataFrame({'ticket_id':['e|ticket:old','e|ticket:second','e|created:123','e|ticket:other'],
            'event_id':['e']*4,'created_at_unix':['','','123',''],
            'raw_description':['Same  text','anything','different','unrelated'],
            'duplicate_group':['textgroup','textgroup','physicalgroup','safe']})
        context=pd.DataFrame({'ticket_id':['new','another'],'event_id':['e']*2,
            'created_at_unix':['','123.0'],'raw_description':['same text','unmatched'],'true_state':[0,1]})
        before=copy.deepcopy(history)
        self.assertEqual(excluded_calibration_groups(history,context),{'textgroup','physicalgroup'})
        self.assertEqual(excluded_calibration_groups(history,context.assign(true_state=[1,0])),
                         {'textgroup','physicalgroup'})
        pd.testing.assert_frame_equal(history,before)

    def test_legacy_reconstruction_requires_same_fold_labels_and_probabilities(self):
        raw=self.frame().assign(fold=0)
        saved=legacy_projection(raw)
        self.assertLess(verify_legacy_reconstruction(raw,saved),1e-12)
        with self.assertRaises(ValueError):verify_legacy_reconstruction(raw,saved.assign(fold=1))
        changed=saved.copy();changed.loc[0,'p_sold']=.3
        with self.assertRaises(ValueError):verify_legacy_reconstruction(raw,changed)

    def test_weighted_calibration_is_invariant_to_duplicate_observations_with_split_weight(self):
        y=np.repeat([0,1,2],5)
        p=np.tile([.8,.1,.1],(15,1))
        first=fit_calibration(y,p,sample_weight=np.ones(15))
        second=fit_calibration(np.repeat(y,2),np.repeat(p,2,axis=0),sample_weight=np.full(30,.5))
        np.testing.assert_allclose(apply_calibration(p,first),apply_calibration(p,second),atol=1e-8)
        for weight in [[0.]*15,[-1.]*15,[np.nan]*15,[1.]]:
            with self.assertRaises(ValueError):fit_calibration(y,p,sample_weight=weight)

    def test_group_exclusion_never_changes_natural_historical_class_proportions(self):
        historical=pd.DataFrame({'true_state':[0]*90+[1]*3+[2]*7,
            'duplicate_group':[str(i) for i in range(100)]})
        retained=historical.iloc[80:].copy()
        weights,prior=historical_prior_weights(historical,retained)
        np.testing.assert_allclose(prior,[.9,.03,.07])
        rates=[weights[retained.true_state.eq(c)].sum()/weights.sum() for c in range(3)]
        np.testing.assert_allclose(rates,prior)
        self.assertLess(prior[1],.5)
        with self.assertRaises(ValueError):
            historical_prior_weights(historical,retained[retained.true_state.ne(1)])

    def test_calibration_uses_past_mature_labels_and_rejects_time_overlap(self):
        raw=pd.DataFrame([{'true_state':c,'duplicate_group':str(c)+'-'+str(i),
            'landmark_at':pd.Timestamp('2026-10-01'),'horizon_days':1,
            'p_active':.7,'p_sold':.15,'p_deleted':.15} for c in range(3) for i in range(3)])
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules',{
            'calibration_bundle':SimpleNamespace(SCHEMA='fixture'),
            'probability_paths':SimpleNamespace(PROJECTION_VERSION='fixture')}):
            model=Path(tmp)/'model';model.write_bytes(b'frozen')
            bundle,details,prior=fit_bundle(raw,'2026-10-15',model,set(),'2026-10-27',minimum_groups=2)
            self.assertFalse(bundle['future_test_labels_used_for_fitting_or_selection'])
            self.assertEqual(bundle['status'],'diagnostic_not_promoted')
            with self.assertRaisesRegex(ValueError,'overlaps'):
                fit_bundle(raw,'2026-10-15',model,set(),'2026-10-10',minimum_groups=2)
            with self.assertRaisesRegex(ValueError,'Immature'):
                fit_bundle(raw,'2026-10-01',model,set(),'2026-10-27',minimum_groups=2)
