import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from endpoint_labels import outcome_tables
from evaluation_overlap import key_matches,mask_for_score,registries
from registration import sha
from test_endpoint_labels import listing,sold,START


class EvaluationOverlapTests(unittest.TestCase):
    def test_later_alias_is_score_only_and_keeps_source_denominator(self):
        initial=pd.DataFrame([listing('first',raw_description='new text'),
                              listing('duplicate',raw_description=' SaME  description '),
                              listing('unseen',raw_description='')])
        final=pd.DataFrame([listing('first',observation_state='alias',canonical_ticket_id='older'),
                            sold('older'),sold('duplicate'),sold('unseen')])
        desc=hashlib.sha256(b'samedescription').hexdigest()
        scope={'demand':[{'id_keys':['concert|ticket:older'],'text_sha256':[desc]}]}
        _,demand,report,flags=outcome_tables(initial,final,[],START,START+pd.Timedelta(days=7),1,
                                             development_scopes=scope)
        self.assertEqual(report['development_overlap']['demand'],
                         {'origin_overlap':1,'learned_after_origin_id_links':1,'all_excluded_source_rows':2})
        saved=demand.assign(served=True,candidate=.2)
        output,details=mask_for_score(saved,flags,'demand')
        self.assertEqual(len(output),len(saved))
        self.assertEqual(output.groupby('ticket_id').served.sum().to_dict(),{'duplicate':0,'first':0,'unseen':4})
        self.assertEqual(details['prediction_rows_removed_from_score'],8)
        self.assertTrue(saved.served.all())
        self.assertTrue(output.candidate.eq(saved.candidate).all())
        self.assertTrue(output.outcome.eq(saved.outcome).all())

    def test_registry_incomplete_or_modified_contract_fails_closed(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp).resolve()/'contract.json'
            path.write_text(json.dumps({'development_overlap':{'demand':{}}}),encoding='utf-8')
            roles={'feature_contract':str(path)}
            manifest={str(path):sha(path)}
            with self.assertRaisesRegex(ValueError,'Every enabled task'):
                registries(roles,manifest,'prespecified',START)
            path.write_text('{}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'changed or not frozen'):
                registries(roles,manifest,'prespecified',START)

    def test_unscoped_legacy_code_can_link_through_later_evidence(self):
        mapping={'tour|ticket:old':'tour|created:anchor',
                 'tour|ticket:new':'tour|created:anchor'}
        keys=pd.Series(['tour|ticket:new','different|ticket:new','different|ticket:old'])
        self.assertEqual(key_matches(keys,mapping,{'ticket:old'}).tolist(),[True,False,True])


if __name__=='__main__':
    unittest.main()
