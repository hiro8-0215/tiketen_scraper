import unittest
from unittest.mock import patch

import pandas as pd

from demand_inference import source_overlap_flags
from demand_overlap import develop_index,overlap
from test_endpoint_labels import START, listing


class DemandOverlapTests(unittest.TestCase):
    def test_fit_roster_ignores_rows_with_no_trainable_interval(self):
        source=pd.DataFrame({'event_id':['act','act'],'ticket_id':['seen','unknown'],
                             'raw_description':['Listed Seat',''],
                             'state_1d':[0,-1],'state_3d':[1,1],'state_5d':[1,1],'state_7d':[1,1]})
        identity={'act|ticket:seen':'act|created:abc','act|ticket:other':'act|created:abc'}
        index=develop_index(source,identity)
        self.assertEqual(index['interval_rows'],[1,1,0,0])
        self.assertEqual(index['used_rows'],1)
        t=pd.DataFrame({'event_id':['act','other','act','act'],
                        'ticket_id':['other','test','unknown','seen'],
                        'raw_description':['new',' listed  SEAT ','','']})
        self.assertEqual(overlap(t,identity,index).seen_id.tolist(),[True,False,False,True])
        self.assertEqual(overlap(t,identity,index).seen_text.tolist(),[False,True,False,False])

    def test_source_alignment_preserves_feature_row_order(self):
        import endpoint_labels  # provides validated snapshot imports
        inputs=pd.DataFrame([listing('a',raw_description='foo'),listing('z',raw_description='bar')])
        features=pd.DataFrame({'event_id':['concert','concert'],'ticket_id':['z','a']},index=[40,30])
        registry={'id_keys':['concert|ticket:a'],'text_sha256':[]}
        with patch('snapshot_inputs.load_raw',return_value=inputs):
            known,_=source_overlap_flags(features,START,None,registry)
            self.assertEqual(known.to_dict(),{40:False,30:True})
            with self.assertRaisesRegex(ValueError,'full verified natural cohort'):
                source_overlap_flags(features.iloc[:1],START,None,registry)


if __name__=='__main__':
    unittest.main()
