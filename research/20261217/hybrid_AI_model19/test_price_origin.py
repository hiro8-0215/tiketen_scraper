import unittest

import pandas as pd

from price_origin import make_features, match_reference_controls
from test_endpoint_labels import START, listing, sold


class PriceOriginTests(unittest.TestCase):
    def test_reference_does_not_consume_own_or_other_current_quotes(self):
        before=START-pd.Timedelta(minutes=10)
        f=pd.DataFrame([
            listing('one',raw_description='quoted text'),
            listing('two',raw_description='quoted again',price='7000'),
            listing('request',raw_description='offer',price='0',is_price_on_request=True),
            sold('past',sold_at=before,last_observed_at=before,price='10000',raw_description='old'),
            sold('future',sold_at=START,last_observed_at=START,price='60000',raw_description='late'),
            sold('unproven',sold_at=before,last_observed_at=before,price='60000',
                 sold_at_source='historical_unknown',raw_description='unknown'),
        ])
        ref,conditional,prior=make_features(f,START)
        f.loc[f.status.eq('listing'),'price']='5'
        changed,other,_=make_features(f,START)
        pd.testing.assert_frame_equal(ref,changed)
        self.assertEqual(prior,10000.)
        self.assertTrue(ref.market_sold_median.eq(10000.).all())
        self.assertEqual(conditional.asof_ask.notna().sum(),2)
        self.assertEqual(conditional.asof_ask.dropna().tolist(),[20000.,7000.])
        self.assertTrue(other.asof_ask.dropna().eq(5.).all())

    def test_reference_comparison_keeps_unserved_denominator(self):
        keys={'ticket_id':['one','two'],'event_id':['event','event']}
        base=pd.DataFrame(keys,).assign(candidate=100,prior_event_median=90,served=True,abstain_reason='')
        control=pd.DataFrame(keys).assign(frozen_model16=[150,None],frozen_model18=[140,140])
        x=match_reference_controls(base,control)
        self.assertEqual(x.served.tolist(),[True,False])
        self.assertEqual(x.abstain_reason.tolist(),['','comparison_input_unavailable'])
        with self.assertRaisesRegex(ValueError,'different source cohorts'):
            match_reference_controls(base,control.iloc[:1])


if __name__=='__main__':
    unittest.main()
