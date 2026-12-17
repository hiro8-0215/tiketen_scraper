"""Permanent regression tests. No real training, network, or LLM generation."""
import tempfile
from contextlib import ExitStack
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

from dataset import canonical_history, boundaries, features
from experiments import (forward_splits, choose_weights, development_selection, feature_schema,
                         settings_from_reference, EXPERTS)
from provenance import fingerprint, write_json, read_json
from workflow import (checkpoint_fit, comparison, reference_overlap, frozen_input_contract,
                      verify_future_inputs, build_frames, develop)
from workflow import train_stage, evaluate, semantic_errors


def synthetic(n=160):
    times = pd.date_range('2026-01-01', periods=n, freq='h')
    return pd.DataFrame(dict(logical_id=[f'id{i}' for i in range(n)], ticket_id=[f't{i}' for i in range(n)],
        event_id=['event']*n, price=[10000.]*n, duplicate_group=[f'text{i}' for i in range(n)],
        prediction_at=times, label_observed_at=times+pd.Timedelta(minutes=1),
        seen_listing=[True]*n, base_price=[9000.]*n, capacity=[np.nan]*n,
        total_stages=[10.]*n, lottery_date=[pd.Timestamp('2025-01-01')]*n,
        semantic_available=[1]*n))


class WorkflowTests(unittest.TestCase):
    def test_semantic_empty_object_is_not_success(self):
        from extract_semantics import parse_json
        with self.assertRaises(ValueError):
            parse_json('{}')

    def test_semantic_unknown_boolean_is_not_true(self):
        from extract_semantics import normalize
        value = normalize({'semantic_is_random':'不明', 'semantic_is_fc_early':'false',
                           'semantic_confidence':'NaN'})
        self.assertEqual(value['semantic_is_random'],0)
        self.assertEqual(value['semantic_is_fc_early'],0)
        self.assertEqual(value['semantic_confidence'],0)

    def test_semantic_json_price_estimate_is_discarded(self):
        from extract_semantics import parse_json
        value = parse_json('{"semantic_seat_level":"アリーナ","semantic_name_status":"本人名義","semantic_is_random":0,"price_estimate":99999}')
        self.assertNotIn('price_estimate',value)
        self.assertEqual(value['semantic_seat_level'],'アリーナ')

    def test_earliest_feature_availability_not_backdated(self):
        raw = pd.DataFrame(dict(logical_id=['a','a','b'], ticket_id=['a','a','b'],
            status=['listing','sold','sold'], price=[9000,10000,11000],
            _first=pd.to_datetime(['2026-01-01']*3),
            _observed=pd.to_datetime(['2026-01-03','2026-01-05','2026-01-04'])))
        frame, _ = canonical_history(raw)
        self.assertEqual(frame.iloc[0].prediction_at, pd.Timestamp('2026-01-03'))
        self.assertEqual(frame.iloc[0].price, 10000)
        self.assertTrue(frame.iloc[0].seen_listing)
        self.assertFalse(frame.iloc[1].seen_listing)

    def test_temporal_fold_purges_late_labels_and_duplicate_text(self):
        frame = synthetic()
        frame.loc[0, 'label_observed_at'] = frame.prediction_at.max()
        frame.loc[1, 'duplicate_group'] = frame.loc[45, 'duplicate_group']
        for fold, a, b in forward_splits(frame, min_train=10, min_valid=10):
            self.assertNotIn(0, a)
            self.assertLess(frame.loc[a, 'label_observed_at'].max(), frame.loc[b, 'prediction_at'].min())
            self.assertFalse(set(frame.loc[a, 'duplicate_group']) & set(frame.loc[b, 'duplicate_group']))
            if fold == 0:
                self.assertNotIn(1, a)

    def test_insufficient_folds_fail_before_training(self):
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            forward_splits(synthetic(20))

    def test_reference_overlap_checks_logical_and_raw_identity(self):
        frame = synthetic(3)
        ref = {'population': pd.DataFrame({'logical_ticket_id': ['id0','different'], 'ticket_id': ['other','t1']})}
        self.assertEqual(reference_overlap(frame, ref).tolist(), [True, True, False])

    def test_global_weight_chooses_accurate_expert(self):
        y = np.array([10000., 20000.])
        p = np.column_stack([y, y+5000])
        np.testing.assert_allclose(choose_weights(y, p, [.5,.5]), [1,0])

    def test_weight_selection_rejects_later_degradation(self):
        oof = pd.DataFrame({'fold':[0,0,1,1,2,2], 'price':[10000.]*6,
                            EXPERTS[0]:[10000.]*4+[15000.]*2, EXPERTS[1]:[15000.]*4+[10000.]*2})
        report = development_selection(oof, np.array([.5,.5]))
        self.assertEqual(report['weight_mode'], 'inherited')
        self.assertEqual(report['weights'], [.5,.5])

    def test_feature_ablation_only_adds_two_prior_columns(self):
        ref = {'payload': {'numeric':['base_price'], 'categorical':['event_id']}}
        frame = synthetic().assign(recent_sold_count=0, recent_sold_shrunk_mean=np.nan)
        a, c = feature_schema(ref, frame, 'compatible')
        b, d = feature_schema(ref, frame, 'recent')
        self.assertEqual(set(b)-set(a), {'recent_sold_count','recent_sold_shrunk_mean'})
        self.assertEqual(c,d)

    def test_forbidden_feature_rejected(self):
        ref = {'payload': {'numeric':['price'], 'categorical':[]}}
        with self.assertRaises(ValueError):
            feature_schema(ref, synthetic(), 'compatible')

    def test_regularization_does_not_reduce_rounds(self):
        ref = {'report': {'final_tuned': {n: {'params':{}, 'iterations':[200,300]} for n in EXPERTS}}}
        options = settings_from_reference(ref, True)
        for n in EXPERTS:
            self.assertEqual(options['inherited'][n]['iterations'], options['regularized'][n]['iterations'])

    def test_completed_expert_reused_without_refit(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'expert.joblib'
            with patch('workflow.fit_expert', return_value={'test_only':True}) as fit:
                a = checkpoint_fit(file, EXPERTS[0], None, [], [], {})
                b = checkpoint_fit(file, EXPERTS[0], None, [], [], {})
                self.assertEqual(a,b)
                fit.assert_called_once()

    def test_future_input_contract_allows_only_additions(self):
        contract = frozen_input_contract({'old.csv':'hash'}, {'text':{'value':1}})
        with patch('workflow.input_manifest', return_value={'old.csv':'hash','new.csv':'new'}), \
             patch('workflow.read_json', return_value={'text':{'value':1},'new text':{'value':2}}), \
             patch('workflow.SEMANTIC_FEATURES_FILE') as path:
            path.exists.return_value = True
            path.relative_to.return_value.as_posix.return_value = 'semantic.json'
            verify_future_inputs(contract)
        with patch('workflow.input_manifest', return_value={'old.csv':'changed'}), \
             patch('workflow.read_json', return_value={'text':{'value':1}}):
            with self.assertRaisesRegex(ValueError, 'Frozen inputs changed'):
                verify_future_inputs(contract)

    def test_row_loss_in_feature_preparation_is_not_silent(self):
        frame = synthetic(3)
        with patch('workflow.features', return_value=frame.iloc[:2]):
            with self.assertRaisesRegex(ValueError, 'population'):
                build_frames(frame, frame.iloc[:2], frame.iloc[2:])

    def test_empty_listing_subset_and_singleton_event_are_reportable(self):
        frame = synthetic(3).assign(seen_listing=False, event_id=['a','b','b'])
        p = {'model16_corrected_input': np.array([11000.]*3), 'model18':np.array([10000.]*3)}
        report = comparison(frame, p, 'model18', boundaries(frame), [], True)
        self.assertIsNone(report['subsets']['listing_observed_before_sold']['metrics'])
        self.assertFalse(report['eligible_for_manual_adoption_review'])
        self.assertFalse(report['auto_promoted'])

    def test_json_has_no_nonstandard_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'result.json'
            write_json(file, {'nan':np.nan, 'boolean':np.bool_(True)})
            self.assertEqual(read_json(file), {'nan':None,'boolean':True})

    def test_semantic_quality_does_not_silently_use_fallbacks(self):
        self.assertTrue(semantic_errors({'required_descriptions':100,'missing_descriptions':0,'cached_unavailable_descriptions':8}))
        self.assertFalse(semantic_errors({'required_descriptions':100,'missing_descriptions':0,'cached_unavailable_descriptions':1}))

    def test_backtest_update_evaluate_orchestration_without_real_training(self):
        train, future = synthetic(600), synthetic(620).iloc[600:].reset_index(drop=True)
        for frame in (train,future):
            frame['recent_sold_count'], frame['recent_sold_shrunk_mean'] = 0,10000.
            frame['event_prior_sold_median'] = 10000.
            frame['raw_description'] = 'valid description'
            frame['status'], frame['timestamp_valid'] = 'sold',True
        universe = pd.concat([train,future],ignore_index=True)
        cutoff, end = train.label_observed_at.max(), future.label_observed_at.max()
        recipe = {'profile':'compatible','numeric':['base_price'],'categorical':['event_id'],
                  'weights':[.5,.5],'settings':{n:{'params':{},'iterations':50} for n in EXPERTS}}
        selection = {'selected':'compatible_inherited','inherited_weights':[.5,.5],
                     'candidates':{'compatible_inherited':recipe,'recent_inherited':dict(recipe,profile='recent')}}
        ref = {'folder':'test-reference','hashes':{'test':'only'},'baseline':{'training_cutoff':str(cutoff)},
               'payload':{'test':'only'},'population':pd.DataFrame({'logical_ticket_id':[],'ticket_id':[]})}
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch('workflow.V2_DIR', Path(directory)))
            stack.enter_context(patch('workflow.reference', return_value=ref))
            stack.enter_context(patch('workflow.input_manifest', return_value={}))
            stack.enter_context(patch('workflow.population_reconciliation', return_value={}))
            stack.enter_context(patch('workflow.semantics_check', return_value=({'required_descriptions':1,'missing_descriptions':0,'cached_unavailable_descriptions':0},{})))
            stack.enter_context(patch('workflow.build_frames', side_effect=lambda u,t,f:(t.copy(),f.copy())))
            stack.enter_context(patch('workflow.features', side_effect=lambda f,*a,**k:f.copy()))
            stack.enter_context(patch('workflow.fit_expert', return_value={'test_only':True}))
            stack.enter_context(patch('workflow.predict', side_effect=lambda p,f:np.full(len(f),10000.)))
            def fake_develop(folder,*args):
                write_json(folder/'selection.json',selection)
                return selection
            stack.enter_context(patch('workflow.develop', side_effect=fake_develop))
            split = stack.enter_context(patch('workflow.split_inputs',return_value=(universe,train,future,cutoff,end,{})))
            args = SimpleNamespace(stage='backtest',reference='legacy',cutoff=None,end=None,refine=False)
            backtest = train_stage(args)
            self.assertTrue(backtest['development_only'])
            split.return_value = (universe,universe,future.iloc[:0],end,end,{})
            args.stage = 'update'
            train_stage(args)
            stack.enter_context(patch('workflow.verify_future_inputs', return_value={'input_manifest': {}, 'changes': {}}))
            later = synthetic(640).iloc[620:].copy()
            later['status'], later['timestamp_valid'] = 'sold', True
            later['raw_description'], later['event_prior_sold_median'] = 'valid description',10000.
            expanded = pd.concat([universe,later],ignore_index=True)
            stack.enter_context(patch('workflow.snapshots',return_value=(expanded,later.label_observed_at.max())))
            args.stage = 'evaluate'
            outcome = evaluate(args)
            self.assertFalse(outcome['training_executed'])
            self.assertEqual(outcome['metrics']['model18']['count'],20)

    def test_development_receives_no_future_frame_and_reuses_fits(self):
        frame = synthetic(600).assign(recent_sold_count=0, recent_sold_shrunk_mean=10000)
        ref = {'payload': {'numeric':['base_price'], 'categorical':['event_id']},
               'report': {'production_weights':{n:.5 for n in EXPERTS},
                          'final_tuned':{n:{'params':{},'iterations':[50]} for n in EXPERTS}}}
        with tempfile.TemporaryDirectory() as directory, \
             patch('workflow.fit_expert', return_value={'test_only':True}) as fit, \
             patch('workflow.predict_expert', side_effect=lambda n,e,f,*args: np.full(len(f),10000.)):
            a = develop(Path(directory), frame, ref, False)
            b = develop(Path(directory), frame, ref, False)
            self.assertEqual(a['selected'], b['selected'])
            self.assertEqual(fit.call_count, 18)
            self.assertEqual(len(a['candidates']), 9)


if __name__ == '__main__':
    unittest.main()
