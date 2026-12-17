from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from alternative_candidate import comparison_text_hash
from alternative_controls import BASE, NO_PRICE, PRIOR, pair
from endpoint_labels import WINDOWS
from evaluation_overlap import get_member,mask_learning_overlap
from fit_alternative_candidate import development_scope, save_comparison_evidence
from registration import PROTOCOL, sha


class AlternativeControlsTest(unittest.TestCase):
    def fixtures(self):
        sites=pd.DataFrame({'event_id':'e','ticket_id':['a','b']})
        fresh=sites.merge(pd.DataFrame({'horizon_days':WINDOWS}),how='cross')
        old=fresh.loc[fresh.ticket_id.eq('a')].assign(p_alternative=[.2,.3,.4,.5])
        candidate=fresh.assign(candidate=fresh.horizon_days.map(dict(zip(WINDOWS,[.1,.2,.3,.4]))),
                               served=True,abstain_reason='')
        return candidate,old

    def test_common_cohort_with_identical_without_price(self):
        candidate,old=self.fixtures()
        joined=pair(candidate,old,[.1,.2,.3,.4],no_upstream_price=True,slot=1)
        self.assertEqual(len(joined),8)
        self.assertEqual(joined.served.sum(),4)
        self.assertEqual(set(joined.filter(items=[BASE,PRIOR,NO_PRICE]).columns),{BASE,PRIOR,NO_PRICE})
        self.assertTrue(joined.candidate.eq(joined[NO_PRICE]).all())
        self.assertTrue(joined.loc[joined.ticket_id.eq('b'),BASE].isna().all())
        self.assertEqual(set(joined.loc[~joined.served,'abstain_reason']),{'archived_control_unavailable'})
        with self.assertRaisesRegex(ValueError,'separately trained'):
            pair(candidate,old,[.1,.2,.3,.4],no_upstream_price=False,slot=1)

    def test_absent_candidate_is_never_filled_from_old(self):
        candidate,old=self.fixtures()
        with self.assertRaisesRegex(ValueError,'No fixed prior'):
            pair(candidate,old,None,no_upstream_price=True,slot=1)
        blank=candidate.assign(candidate=np.nan,served=False,abstain_reason='untrained')
        joined=pair(blank,old,None,no_upstream_price=True,slot=1)
        self.assertFalse(joined.served.any())
        self.assertTrue(joined[PRIOR].isna().all())
        self.assertEqual(joined[BASE].notna().sum(),4)

    def test_registered_scope_roundtrips_and_purges_unicode_near_duplicate(self):
        scope=development_scope({'fit':SimpleNamespace(panel=pd.DataFrame({
            'event_id':['e'],'ticket_id':['old'],'physical':['e|created:0'],
            'text_hash':[comparison_text_hash(' Ａ席　同行 ')]}))},{'e|ticket:alias':'e|created:0'})
        with TemporaryDirectory() as temp:
            stage=Path(temp).resolve()
            stamp='2026-11-20T00:00:00+09:00'
            result=dict(protocol_sha256=sha(PROTOCOL),development_through_jst=stamp)
            save_comparison_evidence(stage,{'fit_prior':dict.fromkeys(WINDOWS,.2)},result,scope)
            for member,spec in result['development_overlap'].items():
                files={str(stage/p):sha(stage/p) for p in spec.values()}
                index=get_member(files,{k:stage/v for k,v in spec.items()},'alternative',member,
                                 {'alternative':stage/'alternative_candidate.joblib'},
                                 sha(PROTOCOL),stamp)
                self.assertEqual(scope,index)
        active=pd.DataFrame({'event_id':['e','e','e'],'ticket_id':['fresh','alias','unique'],
                             'raw_description':['a席   同行','other','']})
        flags,_=mask_learning_overlap(active,{}, {}, {'alternative':[scope]})
        self.assertEqual(flags.alternative.tolist(),[True,True,False])


if __name__=='__main__':
    unittest.main()
