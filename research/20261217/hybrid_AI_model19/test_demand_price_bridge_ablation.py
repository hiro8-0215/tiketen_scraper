import unittest

import numpy as np
import pandas as pd

from demand_price_bridge_ablation import join_exact, recover_codes, with_columns


class DemandPriceBridgeTest(unittest.TestCase):
    def test_exact_codes_ignore_alias_field_and_wrong_forecast_clock(self):
        at=pd.Timestamp('2026-11-27 13:04:47')
        rows=pd.DataFrame({'landmark_at':[at]*4,'event_id':['a']*4,'ticket_id':['p','q','r','s'],
                           'source_ticket_id':['pub','no_match',np.nan,np.nan],'price':[10000]*4})
        ref=pd.DataFrame({'origin':[at,at-pd.Timedelta(days=1)],'event_id':['a','a'],
                          'ticket_id':['pub','no_match'],'physical_id':['p','q'],
                          'past_market':[20000,25000],'prior_event_median':[30000,25000]})
        mapped,ready=join_exact(rows,ref)
        self.assertEqual(ready.tolist(),[True,False,False,False])
        usable=with_columns(mapped.loc[ready],'past_market')
        self.assertAlmostEqual(usable.bridge_log_ask_ratio.iloc[0],np.log(.5))
        with self.assertRaises(ValueError):
            with_columns(mapped,'past_market')

    def test_codes_need_unique_matching_source_content_price_and_quantity(self):
        old=pd.DataFrame({'event_id':['a','a','a','a'],'ticket_id':['a|created:10','a|created:20',
                          'a|created:30','a|ticket:raw'],'raw_description':['one','same','three','four'],
                          'price':[3000]*4,'quantity':[1]*4})
        snap=pd.DataFrame({'event_id':['a']*5,'ticket_id':['one','two','ambiguous','three','raw'],
                           'created_at_unix':['10','20','20','30','40'],
                           'raw_description':['one','same','same','three','four'],'price':[3000]*5,
                           'quantity':[1,1,1,2,1],'status':['listing']*5,'observation_state':['active']*5})
        codes=recover_codes(old,snap)
        self.assertEqual(codes.fillna('').tolist(),['one','','','raw'])
