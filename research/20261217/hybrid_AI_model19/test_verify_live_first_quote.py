import unittest

from verify_live_first_quote import observation_round, plan_from_args


KEYS=['shareCode','status','pricePerTicket','quantity','description']


def poll(clock):
    return {'event_id':'e','schema_version':'event_poll_v2','observed_at_utc':clock,
            'api_fetch_complete':True,'api_active_ids':['a'],'api_active_count':1,'api_ticket_keys':KEYS}


def change(clock):
    fields={'event_id':'e','status_source':'event_api','observation_state':'active',
            'identity_first_observed_at':clock,'perf_date':'2026-12-12','perf_time':'17:00',
            'venue':'hall','quantity':'2','price':'12000','raw_description':'アリーナ 同時入場'}
    return {'ticket_id':'a','newly_observed_listing':True,'observed_at_utc':clock,'after':fields,
            'first_api_quote':{'schema_version':'first_active_api_quote_v1','after':fields,
                               'observed_at_utc':clock}}


class VerifyLiveFirstQuoteTests(unittest.TestCase):
    def test_small_plan_rejects_unbounded_or_duplicate_events(self):
        self.assertEqual(plan_from_args(['p:e','p:f']),{'p':['e','f']})
        for v in (['p:e','q:e'],['p:e','p:f','p:g','p:h'],['https://tickets.example']):
            with self.assertRaises(ValueError):
                plan_from_args(v)

    def test_readback_confirms_first_clock_and_rejects_repeat_or_wrong_prefix(self):
        first='2026-12-05T05:03:00+00:00'
        second='2026-12-05T05:04:00+00:00'
        p1,p2=poll(first),poll(second)
        c1=change(first)
        result,seen=observation_round({'e'},[p1],[],[c1],[],{})
        self.assertEqual(result['event_counts']['e']['verified_first_quotes'],1)
        verify,_=observation_round({'e'},[p1,p2],[p1],[c1],[c1],seen)
        self.assertEqual(verify['event_counts']['e']['previous_code_intersection'],1)
        self.assertEqual(verify['new_change_rows'],0)
        with self.assertRaisesRegex(ValueError,'Duplicate first quote'):
            observation_round({'e'},[p1,p2],[p1],[c1,change(second)],[c1],seen)
        with self.assertRaisesRegex(ValueError,'append-only'):
            observation_round({'e'},[p1,p2],[p1],[],[c1],seen)


if __name__=='__main__':
    unittest.main()
