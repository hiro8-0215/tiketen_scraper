import unittest

import pandas as pd

from endpoint_labels import outcome_tables
from paired_outcomes import attach_outcomes
from demand_inference import source_keys

START = pd.Timestamp('2026-12-15T10:00:00')


def listing(t, **changes):
    row = dict(ticket_id=t,event_id='concert',created_at_unix='',source_file='group_master.csv',
               status='listing',observation_state='active',last_observed_at=START,
               first_observed_at=START-pd.Timedelta(days=1),first_observed_source='scrape_observed',
               price='20000', quantity='2', perf_date='2027-01-31',perf_time='17:00',
               sold_at_source='',sold_at=pd.NaT,is_price_on_request=False)
    return {**row,**changes}


def sold(t, **changes):
    at=START+pd.Timedelta(days=2)
    return listing(t,**{'status':'sold','observation_state':'sold_confirmed',
                        'last_observed_at':at,'sold_at':at,'sold_at_source':'transition_observed',
                        **changes})


class EndpointLabelsTests(unittest.TestCase):
    def test_archived_identity_conversion_requires_original_id(self):
        frame=pd.DataFrame({'event_id':['concert'],'ticket_id':['concert|created:123'],
                            'source_ticket_id':['code123']})
        self.assertEqual(source_keys(frame,True).ticket_id.item(),'code123')
        with self.assertRaisesRegex(ValueError,'original site IDs'):
            source_keys(frame,False)
        with self.assertRaisesRegex(ValueError,'saved original source ID'):
            source_keys(frame.drop(columns='source_ticket_id'),True)

    def test_maturity_unknown_and_unit_quote(self):
        start = pd.DataFrame([listing(t) for t in ('gone','sold','historic','request','deleted','active')])
        observed = pd.DataFrame([sold('sold'),sold('historic',sold_at_source='historical_unknown'),
            sold('request',is_price_on_request=True),listing('deleted',status='deleted',
            observation_state='deleted_confirmed',last_observed_at=START+pd.Timedelta(days=4)),
            listing('active',last_observed_at=START+pd.Timedelta(days=7,minutes=15))])
        end = observed.last_observed_at.max()
        with self.assertRaisesRegex(ValueError,'seven days'):
            outcome_tables(start,observed,[],START,START+pd.Timedelta(days=6),1)
        px, states, report = outcome_tables(start,observed,[],START,end,1)
        quotes = px.set_index('ticket_id').outcome
        self.assertEqual(quotes['sold'],20000)
        self.assertEqual(quotes.notna().sum(),1)
        pivot = states.pivot(index='ticket_id',columns='horizon_days',values='outcome')
        self.assertEqual(pivot.loc['sold'].tolist(),[-1,1,1,1])
        self.assertEqual(pivot.loc['deleted'].tolist(),[-1,-1,2,2])
        self.assertEqual(pivot.loc['historic'].tolist(),[-1,-1,-1,-1])
        self.assertEqual(pivot.loc['gone'].tolist(),[-1,-1,-1,-1])
        self.assertEqual(pivot.loc['active'].tolist(),[-1,-1,-1,0])
        for day in pivot.columns:
            self.assertEqual(int(pivot[day].eq(-1).sum()),
                             sum(report['demand_unknown_by_reason'][str(day)].values()))
        forecast=states[['slot','event_id','ticket_id','horizon_days']].assign(served=True)
        result=attach_outcomes('demand',forecast,states,START.tz_localize('Asia/Tokyo'))
        self.assertEqual(len(result),24)

    def test_post_origin_aliases_never_drop_or_duplicate_forecasts(self):
        source = pd.DataFrame([listing('old'),listing('new'),listing('other')])
        future = pd.DataFrame([listing('old',observation_state='alias',canonical_ticket_id='new'),
                               sold('new'),sold('other')])
        px, _, report = outcome_tables(source,future,[],START,START+pd.Timedelta(days=7),1)
        self.assertEqual(set(px.ticket_id),{'old','new','other'})
        self.assertEqual(report['ambiguous_source_keys'],2)
        self.assertEqual(px.outcome.notna().sum(),1)

    def test_quantity_change_does_not_become_a_same_product_price(self):
        initial=pd.DataFrame([listing('x',quantity='2')])
        future=pd.DataFrame([sold('x',quantity='1')])
        price,demand,audit=outcome_tables(initial,future,[],START,START+pd.Timedelta(days=7),1)
        self.assertEqual(price.outcome.notna().sum(),0)
        self.assertEqual(audit['price_unknown_by_reason']['unknown_or_changed_ticket_count'],1)
        self.assertEqual(demand.loc[demand.horizon_days.eq(3),'outcome'].item(),1)

    def test_bounded_active_poll_can_precede_sale_but_never_follow_it(self):
        source = pd.DataFrame([listing('later'),listing('early')])
        d=START+pd.Timedelta(days=1)
        future = pd.DataFrame([sold('later'),sold('early',sold_at=d+pd.Timedelta(minutes=2))])
        poll = {'schema_version':'event_poll_v2','api_fetch_complete':True,'event_id':'concert',
                'api_active_ids':['later','early'],'api_active_count':2,
                'observed_at_utc':(d+pd.Timedelta(minutes=3)).tz_localize('Asia/Tokyo').isoformat()}
        _, states, _=outcome_tables(source,future,[poll],START,START+pd.Timedelta(days=7),1)
        self.assertEqual(states.loc[states.horizon_days.eq(1)].set_index('ticket_id').outcome.to_dict(),
                         {'later':0,'early':-1})


if __name__ == '__main__':
    unittest.main()
