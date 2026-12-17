"""Model18 safety and storage regression tests; no training or network."""
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from dataset import identity
from legacy_loader import load_snapshot
from experiments import single_expert_selection, EXPERTS, feature_schema
from workflow import final_fit


class Model18Tests(unittest.TestCase):
    def test_split_csv_restores_and_rejects_corruption(self):
        from drive_backup_parts import split_csv
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); source=root/'sample_master.csv'; parts=root/'parts'
            parts.mkdir()
            source.write_text('ticket_id,event_id,status,price\n001,e,sold,10000\n002,e,sold,20000\n',encoding='utf-8')
            split_csv(source,parts,limit=55)
            pd.testing.assert_frame_equal(load_snapshot(root),load_snapshot(parts))
            part=next(parts.glob('*.part*_master.csv'))
            part.write_bytes(part.read_bytes().replace(b'10000',b'99999'))
            with self.assertRaises(ValueError):
                load_snapshot(parts)

    def test_indexed_market_matches_direct_history(self):
        from market import add_market_features
        history = pd.DataFrame({'event_id':['e']*5, 'price':[2000,4000,9000,15000,8000],
            'label_observed_at':pd.to_datetime(['2026-01-01','2026-01-02','2026-01-02','2026-01-20','2026-01-21']),
            'prediction_at':pd.to_datetime(['2025-12-01']*5)})
        rows=pd.DataFrame({'event_id':['e']*4,'prediction_at':pd.to_datetime(['2026-01-01','2026-01-02','2026-01-20','2026-02-01'])})
        result=add_market_features(rows,history,history,'prediction_at')
        for i,row in rows.iterrows():
            prior=history[history.label_observed_at.lt(row.prediction_at)]
            recent=prior[prior.label_observed_at.ge(row.prediction_at-pd.Timedelta(days=14))]
            self.assertEqual(result.loc[i,'event_prior_sold_count'],len(prior))
            self.assertEqual(result.loc[i,'recent_sold_count'],len(recent))
            if len(prior):
                self.assertAlmostEqual(result.loc[i,'event_prior_sold_mean'],prior.price.mean())
                self.assertAlmostEqual(result.loc[i,'event_prior_sold_median'],prior.price.median())
                self.assertAlmostEqual(result.loc[i,'recent_sold_shrunk_mean'],(recent.price.sum()+10*prior.price.median())/(len(recent)+10))

    def test_creation_second_is_not_identity(self):
        frame = pd.DataFrame({'ticket_id':['a','b'], 'event_id':['e','e'], 'created_at_unix':[42,42]})
        self.assertEqual(identity(frame).nunique(), 2)

    def test_missing_id_stops(self):
        with self.assertRaises(ValueError):
            identity(pd.DataFrame({'ticket_id':['']}))

    def test_plain_gzip_equal_and_leading_zero_id_retained(self):
        raw = b'ticket_id,event_id,status,price\n001,e,sold,10000\n'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a,b = root/'plain',root/'packed'
            a.mkdir(); b.mkdir()
            (a/'sample_master.csv').write_bytes(raw)
            (b/'sample_master.csv.gz').write_bytes(gzip.compress(raw))
            pd.testing.assert_frame_equal(load_snapshot(a), load_snapshot(b))
            self.assertEqual(load_snapshot(b).ticket_id.iloc[0], '001')

    def test_zero_weight_model_not_fit(self):
        recipe = dict(numeric=[], categorical=[], weights=[1,0], settings={EXPERTS[0]: {}})
        with tempfile.TemporaryDirectory() as directory, patch('workflow.checkpoint_fit', return_value={}) as fit:
            p = final_fit(Path(directory), pd.DataFrame({'logical_id':['a']}), recipe, '2026-01-01')
            self.assertEqual(list(p['experts']), [EXPERTS[0]])
            fit.assert_called_once()

    def test_single_uses_last_fold_only(self):
        oof = pd.DataFrame({'fold':[0,1,2], 'price':[10000]*3, EXPERTS[0]:[1,1,10000], EXPERTS[1]:[1,1,12000]})
        self.assertEqual(single_expert_selection(oof,0)['check']['mae_yen'], 0)

    def test_semantic_ablation_retains_other_features(self):
        ref={'payload':{'numeric':['base_price','semantic_confidence'], 'categorical':['semantic_name_status','venue']}}
        frame=pd.DataFrame(columns=['base_price','semantic_confidence','semantic_name_status','venue'])
        self.assertEqual(feature_schema(ref,frame,'no_semantic'), (['base_price'],['venue']))

if __name__ == '__main__':
    unittest.main()
