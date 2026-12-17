import unittest

import pandas as pd

from demand_inventory_evidence import assess,lookback
from demand_snapshot_ablation import chronological,current_only


ORIGIN=pd.Timestamp('2026-11-20 12:00')


def poll(at,codes):
    return {'observed_at_utc':at.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
            'schema_version':'event_poll_v2','api_fetch_complete':True,'event_id':'e',
            'api_active_ids':list(codes),'api_active_count':len(codes),
            'api_ticket_keys':['shareCode','status','pricePerTicket','quantity','description']}


class PreOriginInventoryTest(unittest.TestCase):
    def test_presence_does_not_imply_lookback_completeness(self):
        codes=[str(i) for i in range(20)]
        f=pd.DataFrame({'ticket_id':codes,'event_id':'e','landmark_at':ORIGIN,
                        'first_observed_at':ORIGIN,'created_at_unix':''})
        earlier=ORIGIN-pd.Timedelta(hours=1)
        later=ORIGIN+pd.Timedelta(minutes=1)
        result=assess(f,[poll(earlier,['0']),poll(ORIGIN,codes),poll(later,codes)])
        e=result['events']['e']
        self.assertEqual(e['last_complete_poll_matches'],20)
        self.assertEqual(e['first_seen_evidence']['same_id_seen_in_earlier_complete_poll'],1)
        self.assertEqual(e['first_seen_evidence']['new_to_inventory_since_previous_complete_poll'],19)
        self.assertEqual(e['coverage_blockers_by_window']['1'],'no_complete_poll_at_window_start')
        self.assertEqual(result['poll_audit']['ignored_post_origin_poll'],1)

    def test_boundaries_and_internal_conflict_refuse_certification(self):
        order=list(pd.date_range(ORIGIN-pd.Timedelta(days=1),ORIGIN,freq='h'))
        self.assertEqual(lookback(order,set(),ORIGIN,1),'')
        self.assertEqual(lookback(order,{order[4]},ORIGIN,1),'conflicting_complete_inventory')
        self.assertEqual(lookback(order[:5]+order[8:],set(),ORIGIN,1),'gap_over_two_hours')
        self.assertEqual(lookback(order[:-4],set(),ORIGIN,1),'latest_complete_poll_stale')

    def test_strict_recipe_and_timing(self):
        n,c=current_only(['seller_rating','price','days_since_listing','market_active_count',
                          'market_prior_sold_count','market_price_min','price_to_prior_sold_median',
                          'market_sold_7d','fair_price','base_price'],['group_slug','venue'])
        self.assertEqual(n,['seller_rating','price','market_active_count','market_price_min'])
        self.assertEqual(c,['group_slug','venue'])
        d=lambda day:ORIGIN+pd.Timedelta(days=day)
        chronological(d(0),d(1),d(8),d(9),d(16))
        with self.assertRaisesRegex(ValueError,'disjoint'):
            chronological(d(0),d(1),d(8),d(7),d(15))


if __name__=='__main__':
    unittest.main()
