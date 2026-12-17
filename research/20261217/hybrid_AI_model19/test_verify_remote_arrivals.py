import hashlib
import json
import unittest

from verify_remote_arrivals import reconstruct


NAME='ticket_changes_20261120_001.jsonl'


class FirstSightingsParityTest(unittest.TestCase):
    def test_checks_scope_count_and_exact_utf8_bytes(self):
        payload={'ticket_id':'a','observed_at_utc':'2026-11-20T03:07:45+00:00',
                 'after':{'raw_description':'同時入場・2枚'},'first_api_quote':{'schema_version':'first_active_api_quote_v1'}}
        raw={'newly_observed_id':True,**payload}
        blob=(json.dumps(raw)+'\n').encode('utf-8')
        expected=(json.dumps(payload,ensure_ascii=False)+'\n').encode('utf-8')
        meta={'arrival_scope':{'from_utc_date':'2026-11-20','through_utc_date':'2026-11-20',
                               'raw_blob_count':1,'rows':1},
              'evidence_hashes':{'arrival_evidence.jsonl':hashlib.sha256(expected).hexdigest()}}
        report=reconstruct(meta,{NAME:'fake'},lambda _:blob)
        self.assertEqual(report['row_count'],1)
        meta['arrival_scope']['rows']=2
        with self.assertRaisesRegex(ValueError,'differs'):
            reconstruct(meta,{NAME:'fake'},lambda _:blob)
        meta['arrival_scope']['raw_blob_count']=2
        with self.assertRaisesRegex(ValueError,'file count'):
            reconstruct(meta,{NAME:'fake'},lambda _:self.fail('Should reject before reading blobs'))
