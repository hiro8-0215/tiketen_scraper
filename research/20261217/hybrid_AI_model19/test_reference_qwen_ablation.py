import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from reference_qwen_ablation import (DOMAIN, FLAGS, LATE_QWEN_COLUMNS, SCHEMA, SEMANTIC_COLUMNS, compare, encode,
                                      extract_archive, late_cache_comparison, sha)


def rich(**changes):
    return {**{k:v[0] for k,v in DOMAIN.items()}, **dict.fromkeys(FLAGS,0),
            'semantic_source':'qwen15','semantic_schema_version':SCHEMA,'semantic_available':1,**changes}


class ReferenceQwenAblationTests(unittest.TestCase):
    def test_encoder_only_takes_declared_semantics_and_rejects_malformed_rows(self):
        normal=encode(rich())
        self.assertEqual(len(normal),len(SEMANTIC_COLUMNS))
        self.assertEqual(normal,encode(rich(price_estimate=1000000,semantic_confidence=-50)))
        self.assertIsNone(encode(rich(semantic_source='model13_legacy')))
        self.assertIsNone(encode(rich(semantic_winning_route='5000円')))
        self.assertIsNone(encode(rich(semantic_is_random='0')))

    def test_exact_text_and_conflicting_archives_fail_closed(self):
        with TemporaryDirectory() as tmp:
            a,b=(Path(tmp)/n for n in ('a.json','b.json'))
            a.write_text(json.dumps({'exact':rich(),' exact ':rich(),'conflict':rich()}),encoding='utf-8')
            b.write_text(json.dumps({'conflict':rich(semantic_seat_level='スタンド')}),encoding='utf-8')
            rows,audit=extract_archive([a,b],[sha(a),sha(b)],{'exact','conflict'})
            self.assertEqual(set(rows),{'exact'})
            self.assertEqual(audit['disputed_exact_description_keys_excluded'],1)
            with self.assertRaisesRegex(ValueError,'pinned bytes'):
                extract_archive([a,b],['bad',sha(b)],{'exact'})

    def test_missing_qwen_rows_do_not_fit_or_receive_artificial_features(self):
        at=pd.Timestamp('2026-11-19 12:00:00')
        old=at-pd.Timedelta(days=10)
        table=pd.DataFrame([{'origin':origin,'available_at':origin+pd.Timedelta(days=2),'physical_id':ticket,
                             'text_group':text,'raw_description':text,'event_id':'test'} for origin,ticket,text in
                            [(old,'x','found'),(at,'y','found also'),(at,'z','missing')]])
        encoded={t:encode(rich()) for t in ('found','found also')}
        counts,folds,result,models,_=compare({at:table},{at:({'y','z'},{'missing','found also'})},[at],encoded)
        self.assertEqual(counts[0]['matched_prior_rows'],1)
        self.assertEqual(counts[0]['matched_confirmed_rows'],1)
        self.assertFalse(counts[0]['eligible_by_coverage_only'])
        self.assertEqual((folds,result,models),([],None,{}))

    def test_outcome_scoped_late_cache_never_fills_prior_training(self):
        at=pd.Timestamp('2026-11-27 13:04:47')
        old=at-pd.Timedelta(days=10)
        def rows(origin, texts):
            return pd.DataFrame([{'origin':origin,'available_at':origin+pd.Timedelta(days=2),
                                  'physical_id':f'{origin}-{i}','text_group':text,'raw_description':text,
                                  'event_id':['a','b'][i%2],'price':10000,'event_median_baseline':9000}
                                 for i,text in enumerate(texts)])
        first=rows(old,['base']*80+['late_text'])
        last=rows(at,['late_text']*26)
        base={'base':encode(rich())}
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            endpoint=path/'endpoint.json'
            endpoint.write_text(json.dumps({'origin_receipt_sha256':'source','observed_origin_jst':
                                            at.tz_localize('Asia/Tokyo').isoformat()}))
            (path/'description_probe_scope.json').write_text(json.dumps({
                'status':'retroactive_confirmed_sale_description_probe_only','origin_evidence_sha256':'source',
                'endpoint_development_receipt_sha256':sha(endpoint)}))
            cache=path/'price_semantic_features.json'
            cache.write_text(json.dumps({'late_text':rich()}))
            (path/'price_semantic_report.json').write_text(json.dumps({'status':'completed','sha256':sha(cache)}))
            saved={}
            with patch('reference_qwen_ablation.fit',return_value=object()) as fit, \
                    patch('reference_qwen_ablation.predict',side_effect=lambda model,data,cols:np.repeat(12000,len(data))):
                r=late_cache_comparison(path,endpoint,{old:first,at:last},{at:(set(),set())},[at],base,save=saved)
        self.assertEqual(r['status'],'late_pair_evaluated_separately')
        self.assertEqual(r['train_rows_from_general_cache_only'],80)
        self.assertEqual(r['paired_rows'],26)
        self.assertEqual([len(call.args[0]) for call in fit.call_args_list],[80,80,80])
        self.assertEqual(saved['features'],LATE_QWEN_COLUMNS)
        self.assertEqual(saved['origin_jst'],str(at))
        self.assertLess(pd.Timestamp(r['maximum_training_label_known_jst']),at)
        self.assertEqual(r['basis_source_receipt_sha256'],'source')


if __name__=='__main__':
    unittest.main()
