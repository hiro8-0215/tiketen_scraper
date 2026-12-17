import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from demand_source_pack import asof_states,keep_semantics
from test_endpoint_labels import START,listing,sold


class DemandSourcePackTests(unittest.TestCase):
    def test_market_rejects_later_and_uncertain_state(self):
        prior=START-pd.Timedelta(hours=1)
        future=START+pd.Timedelta(seconds=1)
        rows=pd.DataFrame([listing('active'),listing('late',content_checked_at=future),
            listing('maybe',status='deleted',observation_state='absent_unknown'),
            sold('historical',sold_at=prior,last_observed_at=prior,sold_at_source='historical_unknown'),
            sold('valid',sold_at=prior,last_observed_at=prior)])
        market=asof_states(rows,START,())
        self.assertEqual(set(market.ticket_id),{'active','valid'})
        self.assertTrue(market.loc[market.status.eq('listing')].sold_at.isna().all())

    def test_partial_or_later_semantics_is_kept_as_abstention(self):
        a=pd.DataFrame({'raw_description':['present','absent','present'],
                        'ticket_id':['a','b','c'],
                        'content_checked_at':[START,pd.NaT,START+pd.Timedelta(seconds=1)]})
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'cache.csv'
            pd.DataFrame({'text_hash':[hashlib.sha256(b'present').hexdigest()],
                          'semantic_schema_version':['schema'],
                          'semantic_source':['valid'],'numeric':[1]}).to_csv(p,index=False)
            result=keep_semantics(a,p,['numeric'],['numeric'],'schema',START)
        self.assertEqual(result.source_abstain_reason.tolist(),
                         ['','missing_verified_semantics','content_not_known_by_origin'])
        self.assertEqual(result.ticket_id.tolist(),a.ticket_id.tolist())
