import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from reference_qwen_ablation import LATE_QWEN_COLUMNS, DOMAIN, FLAGS, SCHEMA
from registration import sha
from score_price_development import (confirmed_description_scope, paired_summary, reference_compare,
                                     scoped_qwen_forecast)


class DevelopmentPriceScoreTests(unittest.TestCase):
    def setUp(self):
        self.pred=pd.DataFrame({'event_id':['one','two','two','three'],
                                'ticket_id':['a','b','c','d'],'served':[True,True,True,False],
                                'candidate':[4000,57000,33000,np.nan],'ask':[6000,50000,39000,8500]})
        self.label=self.pred[['event_id','ticket_id']].assign(outcome=[5000,50000,np.nan,9000])

    def test_same_rows_coverage_and_price_slices(self):
        report=paired_summary(self.pred,self.label,['ask'])
        self.assertEqual(report['source_rows'],4)
        self.assertEqual(report['confirmed_rows'],3)
        self.assertEqual(report['scored_identical_rows'],2)
        self.assertEqual(report['confirmed_but_abstained'],1)
        self.assertEqual(report['all']['methods']['candidate'],{'mae_yen':4000.,'mape_pct':17.,'bias_yen':3000.})
        self.assertEqual(report['all']['methods']['ask']['mae_yen'],500.)
        self.assertEqual(report['price_slices']['low']['rows'],1)
        self.assertEqual(report['price_slices']['high']['rows'],1)
        self.assertEqual(report['leave_one_event_out']['one']['methods']['candidate']['mae_yen'],7000.)

    def test_missing_comparator_and_changed_cohort_fail(self):
        with self.assertRaisesRegex(ValueError,'identical'):
            paired_summary(self.pred,self.label.iloc[:3],['ask'])
        with self.assertRaisesRegex(ValueError,'every declared'):
            paired_summary(self.pred.assign(ask=np.nan),self.label,['ask'])

    def test_control_trained_at_source_clock_fails_before_any_features_are_read(self):
        source=pd.Timestamp('2026-11-27 13:04:47')
        cutoffs={'frozen_model16':'2026-11-26T13:04:47+09:00',
                 'frozen_model18':'2026-11-27T04:04:47Z'}
        with patch('price_legacy_baselines.frozen_controls',return_value=({},[],cutoffs)), \
                patch('price_legacy_baselines.manual_controls') as manuals:
            with self.assertRaisesRegex(ValueError,'precede'):
                reference_compare(None,None,source,None,None,None)
            manuals.assert_not_called()

    def test_offline_scope_uses_source_text_and_excludes_learned_ids(self):
        src=self.pred[['event_id','ticket_id']].assign(raw_description=['old source','trained','unknown','shared'])
        excluded=self.pred[['event_id','ticket_id']].assign(reference_price_all_controls=[False,True,False,False])
        outcomes=self.label.assign(raw_description='not source text')
        self.assertEqual(confirmed_description_scope(src,outcomes,excluded),['old source','shared'])
        # A new admissible amount (even a large difference) cannot change the
        # Qwen input description or which confirmed text is decoded.
        self.assertEqual(confirmed_description_scope(src,outcomes.assign(outcome=outcomes.outcome*10),excluded),
                         ['old source','shared'])

    def test_scoped_qwen_does_not_predict_uncached_text_or_accept_another_endpoint(self):
        at=pd.Timestamp('2026-11-27 13:04:47')
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            basis=root/'basis.json'
            basis.write_text(json.dumps({'manual_hashes':{'example':'digest'}}))
            cache=root/'cache.json'
            cache.write_text(json.dumps({'exact':{**{k:v[0] for k,v in DOMAIN.items()},**dict.fromkeys(FLAGS,0),
                'semantic_source':'qwen15','semantic_schema_version':SCHEMA,'semantic_available':1}}))
            model=root/'late_development_qwen.joblib'
            joblib.dump({'model':'test','features':LATE_QWEN_COLUMNS,'origin_jst':str(at)},model)
            (root/'report.json').write_text(json.dumps({
                'archive_scope_sha256':sha(basis),'fixed_terminal_receipt_sha256':'exact_end',
                'late_development_weights_sha256':sha(model),'separate_late_description_only_diagnostic':{
                'status':'late_pair_evaluated_separately','origin_jst':str(at),
                'maximum_training_label_known_jst':str(at-pd.Timedelta(seconds=1)),
                'basis_source_receipt_sha256':'origin','supplement_cache':{'archives':[{'sha256':sha(cache)}]}}}))
            frame=self.label[['event_id','ticket_id']].assign(raw_description=['exact',' exact','missing',''])
            with patch('reference_feature_ablation.read_manual',return_value=(None,None,{'example':'digest'})), \
                    patch('reference_feature_ablation.source_features',return_value=frame), \
                    patch('reference_feature_ablation.predict',return_value=np.array([5000.])) as predict:
                with self.assertRaisesRegex(ValueError,'exact past-only'):
                    scoped_qwen_forecast(root,basis,'origin','other_end',None,at,cache,sha(cache))
                predict.assert_not_called()
                values,_=scoped_qwen_forecast(root,basis,'origin','exact_end',None,at,cache,sha(cache))
        self.assertEqual(values.ticket_id.tolist(),['a'])
        self.assertEqual(values.show_qwen_candidate.tolist(),[5000.])


if __name__=='__main__':
    unittest.main()
