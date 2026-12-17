import hashlib
import unittest

import pandas as pd

from price_overlap import overlap, roster


class PriceOverlapTests(unittest.TestCase):
    def test_uses_alias_and_exact_text_without_collapsing_source_rows(self):
        duplicate=hashlib.sha1('same text'.replace(' ','').encode()).hexdigest()
        trained=pd.DataFrame({'logical_id':['ev|created:time'],'duplicate_group':[duplicate]})
        saved=roster(trained,{'ev|ticket:a':'ev|created:time'})
        original=pd.DataFrame({'event_id':['ev','ev','ev','others'],'ticket_id':['b','c','d','a'],
                               'raw_description':['new',' Same  Text ','new','new']})
        asof={'ev|ticket:b':'ev|created:time','ev|created:time':'ev|created:time'}
        report=overlap(original,asof,saved)
        self.assertEqual(report.seen_id.tolist(),[True,False,False,False])
        self.assertEqual(report.seen_text.tolist(),[False,True,False,False])
        self.assertEqual(len(report),len(original))

    def test_rejects_missing_text_group_or_keys(self):
        with self.assertRaises(ValueError):
            roster(pd.DataFrame({'logical_id':['x'],'duplicate_group':[None]}),{})


if __name__=='__main__':
    unittest.main()
