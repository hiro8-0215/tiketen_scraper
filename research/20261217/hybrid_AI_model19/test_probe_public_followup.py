import unittest

import pandas as pd

from probe_public_followup import audit_first_records, choose_for_followup, lookup_category


START=pd.Timestamp('2026-12-05 13:01:00')
LATER=START+pd.Timedelta(hours=1)


class FollowupTests(unittest.TestCase):
    def test_lookup_only_counts_public_proof_with_consistent_identity(self):
        current={'new','retained'}
        added={'new'}
        def kind(payload):
            return lookup_category(payload,'old','event',current,added)
        def response(code,status='active',event='event',**more):
            return {'shareCode':code,'status':status,'eventId':event,**more}
        self.assertEqual(kind(None),'public_null_still_unknown')
        self.assertEqual(kind(response('new')),'alias_to_newly_listed_active')
        self.assertEqual(kind(response('other')),'alias_to_active_not_in_archive')
        self.assertEqual(kind(response('retained')),'alias_to_other_active_in_archive')
        self.assertEqual(kind(response('new',event='different')),'unverified_event')
        self.assertEqual(kind(response('new',isSold=True)),'contradictory_public_state')
        self.assertEqual(kind(response('new',status={})), 'unverified_public_status')
        self.assertEqual(kind(response('old','inactive')),'same_id_publicly_inactive')
        self.assertEqual(kind(response('old','completed')),'same_id_publicly_sold')
        self.assertEqual(kind(response('old','cancelled')),'same_id_publicly_cancelled')

    def test_bounded_adjacent_sample_and_stale_or_conflicting_polls(self):
        inv={'event':{START:{'a','b','c','d','e','keep'},
                      LATER:{'keep','f','g','h','i','j'}}}
        chosen=choose_for_followup(inv,{'event':set()},LATER+pd.Timedelta(minutes=30))['event']
        self.assertEqual(len(chosen['dropped']),3)
        self.assertTrue(set(chosen['dropped'])<inv['event'][START])
        self.assertEqual(chosen['retained'],['keep'])
        self.assertEqual(choose_for_followup(inv,{'event':set()},LATER+pd.Timedelta(hours=3)),{})
        self.assertEqual(choose_for_followup(inv,{'event':{START+pd.Timedelta(minutes=10)}},LATER),{})

    def test_full_legacy_fields_do_not_become_native_first_quote(self):
        pairs={'e':{'previous':{'old'},'current':{'new'},'after':LATER}}
        utc=LATER.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat()
        fields=dict(event_id='e',observation_state='active',status='listing',raw_description='アリーナ席 同時入場',
                    status_source='event_api',quantity='2',price='17000',perf_date='2027-01-31',
                    perf_time='17:00',venue='venue',identity_first_observed_at=utc)
        piece={'ticket_id':'new','newly_observed_id':True,'newly_observed_listing':True,
               'observed_at_utc':utc,'after':fields}
        audit=audit_first_records([piece],pairs,LATER)['e']
        self.assertEqual(audit['unsealed_after_has_all_terms_and_quote'],1)
        self.assertEqual(audit['rows_with_native_first_api_quote'],0)
        native={**piece,'first_api_quote':{'schema_version':'first_active_api_quote_v1','observed_at_utc':utc,
                                           'after':fields}}
        self.assertEqual(audit_first_records([native],pairs,LATER)['e'][
            'latest_poll_verified_quote_with_all_comparison_terms'],1)
        not_first={**native,'first_api_quote':{**native['first_api_quote'],'observed_at_utc':
                                              START.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat()}}
        result=audit_first_records([not_first],pairs,LATER)['e']
        self.assertEqual(result['rows_with_native_first_api_quote'],1)
        self.assertNotIn('latest_poll_verified_first_api_quotes',result)


if __name__=='__main__':
    unittest.main()
