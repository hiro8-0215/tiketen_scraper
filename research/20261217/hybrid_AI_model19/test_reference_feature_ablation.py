import unittest

import numpy as np
import pandas as pd

from reference_feature_ablation import exact_show, prior_rows, prove_price_link, source_features

START=pd.Timestamp('2026-11-27 13:04:47')


class ReferenceAblationTest(unittest.TestCase):
    def test_alias_needs_price_capture_time_evidence(self):
        dates=[START,START+pd.Timedelta(days=1)]
        rows=pd.DataFrame({'event_id':['t']*3,'ticket_id':['old','old','exact'],
                           'sold_ticket_id':['new','new','exact'],'available_at':[dates[0],dates[1],dates[0]]})
        mapping={'t|ticket:old':'t|ticket:new','t|ticket:new':'t|ticket:new'}
        self.assertEqual(prove_price_link(rows,{dates[0]:{},dates[1]:mapping}).tolist(),[False,True,True])

    def test_training_purges_ids_text_and_same_time_or_parallel_windows(self):
        cases=pd.DataFrame({'origin':[START-pd.Timedelta(days=i) for i in (8,8,8,8,6)],
                            'available_at':[START-pd.Timedelta(seconds=i) for i in (1,1,1,0,1)],
                            'physical_id':['safe','seen_id','third','fourth','parallel'],
                            'text_group':['a','b','seen_text','d','e']})
        self.assertEqual(prior_rows(cases,START,({'seen_id'},{'seen_text'})).physical_id.tolist(),['safe'])

    def test_exact_show_requires_time_and_does_not_collapse_matinee_evening(self):
        inputs=pd.DataFrame({'event_id':['tour']*4,'venue':[' hall',' ＨＡＬＬ',' hall','hall'],
                             'perf_date':['2026/12/20']*4,'perf_time':['09:00','9:00','18:00','']})
        keys=exact_show(inputs)
        self.assertEqual(keys.iloc[0],keys.iloc[1])
        self.assertNotEqual(keys.iloc[0],keys.iloc[2])
        self.assertTrue(pd.isna(keys.iloc[3]))

    def test_all_active_asks_unused_and_unknown_show_has_no_sold_comparable(self):
        basis={'event_id':'tour','venue':'hall','source_file':'example_master.csv',
               'raw_description':'FC初期 アリーナ','quantity':'2','first_observed_at':START-pd.Timedelta(days=10),
               'perf_date':'2026-12-12','perf_time':'18:00','price':'6000','status':'listing',
               'observation_state':'active','sold_at_source':'','sold_at':pd.NaT,
               'last_observed_at':START,'state_checked_at':START}
        old=START-pd.Timedelta(days=1)
        sold={**basis,'ticket_id':'p','logical_id':'p','price':'13000','status':'sold','perf_time':'18:00',
              'observation_state':'sold_confirmed','sold_at_source':'transition_observed','sold_at':old,
              'last_observed_at':old,'state_checked_at':old}
        inputs=pd.DataFrame([{**basis,'ticket_id':'a','logical_id':'a'},
                             {**basis,'ticket_id':'b','logical_id':'b','perf_time':''},
                             {**basis,'ticket_id':'c','logical_id':'c','perf_time':'12:00'},sold])
        # No metadata for these source fixtures; encode missing values.
        empty_manual={'tour':(['event_id','artist_id'],pd.DataFrame(columns=['event_id','artist_id',
                              'listed_base_price','listed_stages','listed_seat_rule'])),
                      'venue':(['venue'],pd.DataFrame(columns=['venue','listed_capacity'])),
                      'artist':(['artist_id'],pd.DataFrame(columns=['artist_id','listed_fc_size']))}
        manual=(old,empty_manual)
        x=source_features(inputs,START,manual)
        adjusted=inputs.copy()
        adjusted.loc[adjusted.status.eq('listing'),'price']='999999'
        pd.testing.assert_frame_equal(x,source_features(adjusted,START,manual))
        np.testing.assert_array_equal(x.event_sold_median,[13000]*3)
        self.assertEqual(x.show_sold_median.iloc[0],13000)
        self.assertTrue(x.show_sold_median.iloc[1:].isna().all())
        self.assertTrue(pd.isna(x.show_sold_count.iloc[1]))
        self.assertEqual(x.show_sold_count.iloc[2],0)


if __name__=='__main__':
    unittest.main()
