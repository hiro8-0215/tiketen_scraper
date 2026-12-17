import unittest

import pandas as pd

from audit_poll_windows import assess


START = pd.Timestamp('2026-11-27 13:00')


def poll(hour, keys=('a',), event='concert'):
    at = (START+pd.Timedelta(hours=hour)).tz_localize('Asia/Tokyo').tz_convert('UTC')
    return {'event_id':event,'observed_at_utc':at.isoformat(),
            'schema_version':'event_poll_v3','api_fetch_complete':True,
            'api_active_ids':list(keys),'api_active_count':len(keys),
            'api_ticket_keys':['shareCode','status','pricePerTicket','quantity','description']}


class WindowAudit(unittest.TestCase):
    def test_observed_chain_not_calendar_time_certifies_only_cadence(self):
        end = START + pd.Timedelta(days=6)
        complete = [poll(h) for h in range(145)]
        result = assess(iter(complete),START,end)
        self.assertEqual(result['horizons']['5'],{'cadence_covered_only':1})
        self.assertEqual(result['horizons']['7'],{'calendar_not_mature':1})
        self.assertFalse(result['ticket_equivalence_or_forecast_ready'])
        result = assess(complete[:20],START,end)
        self.assertEqual(result['horizons']['1'],{'missing_poll_at_or_after_deadline':1})

    def test_exact_two_hours_allowed_and_conflicting_poll_not_allowed(self):
        end = START + pd.Timedelta(days=1)
        rows=[poll(h) for h in range(0,25,2)]
        self.assertEqual(assess(rows,START,end)['horizons']['1'],{'cadence_covered_only':1})
        self.assertEqual(assess(rows[:4]+rows[5:],START,end)['horizons']['1'],{'gap_over_two_hours':1})
        self.assertEqual(assess([*rows,poll(8,['b'])],START,end)['horizons']['1'],
                         {'contradictory_complete_inventories':1})

    def test_excludes_stale_empty_future_and_legacy_origins(self):
        rows=[poll(-3,event='stale'),poll(0,keys=(),event='empty'),poll(1,event='future'),
              {**poll(0,event='legacy'),'schema_version':'event_poll_v1','complete':True},poll(-2)]
        result=assess(rows,START,START+pd.Timedelta(hours=24))
        self.assertEqual(list(result['events']),['concert'])
        self.assertEqual(result['excluded_polls']['not_complete_active_inventory'],1)

    def test_long_gap_distinguishes_an_invalid_attempt_from_a_missing_one(self):
        rows=[poll(0),poll(3),poll(1,event='other'),
              {**poll(2),'api_fetch_complete':False,'failure_reason':'event_poll_failed'}]
        result=assess(iter(rows),START,START+pd.Timedelta(days=1))
        one=result['events']['concert']['windows']['1']
        self.assertEqual(one['status'],'gap_over_two_hours')
        self.assertFalse(one['complete_poll_at_or_after_deadline'])
        self.assertEqual(one['longest_gap_evidence'],{
            'before_jst':'2026-11-27T13:00:00+09:00','after_jst':'2026-11-27T16:00:00+09:00',
            'other_events_observed_between':1,'attempts_for_same_event':{'event_poll_failed':1}})
