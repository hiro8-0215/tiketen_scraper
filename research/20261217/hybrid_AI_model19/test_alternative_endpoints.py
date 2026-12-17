import unittest

import pandas as pd

from alternative_endpoints import alternatives, buy_labels, qualified, unresolved_code_turnover, variant
from paired_outcomes import attach_outcomes
from test_endpoint_labels import START,listing

DAYS=pd.Timedelta(days=7)
END=START+DAYS+pd.Timedelta(hours=1)
META={'arrival_scope':{'from_utc_date':'2026-12-15','through_utc_date':'2026-12-22'},
      'evidence_hashes':{'arrival_evidence.jsonl':'example'}}


def coverage():
    return [{'schema_version':'event_poll_v2','api_fetch_complete':True,'event_id':'concert',
             'api_ticket_keys':[],'api_active_count':0,'api_active_ids':[],
             'observed_at_utc':x.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat()}
            for x in pd.date_range(START,END,freq='h')]


def offer(t, price, elapsed, text='アリーナ席 同時入場', quantity='2'):
    at=START+pd.Timedelta(elapsed)
    return {'ticket_id':t,'observed_at_utc':at.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
            'after':{'event_id':'concert','raw_description':text,'price':price,'quantity':quantity,
                     'identity_first_observed_at':at.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                     'perf_date':'2027-01-31','perf_time':'17:00','venue':'venue',
                     'observation_state':'active'}}


class AlternativeEndpointTests(unittest.TestCase):
    def setUp(self):
        self.a=listing('original',raw_description='アリーナ席 同時入場',venue='venue')
        self.original=pd.DataFrame([self.a])
        self.polls=coverage()

    def evidence(self, history=(), *, polls=None, future=None, meta=META):
        data=pd.DataFrame(future or [self.a])
        result,_=alternatives(self.original,data,self.polls if polls is None else polls,
                              history,START,END,1,meta)
        return result

    def test_first_observed_offer_not_cheapest_and_endpoint_is_not_input(self):
        later=[self.a,listing('initial',first_observed_at=START+pd.Timedelta(hours=30),price='1000')]
        first=offer('initial','17000','30h')
        result=self.evidence([first,offer('second','8000','42h')],future=later)
        self.assertEqual(result.outcome.tolist(),[0,1,1,1])
        self.assertEqual(result.first_offer_savings.tolist(),[0,3000,3000,3000])
        f=result[['slot','event_id','ticket_id','horizon_days']].assign(served=True)
        self.assertEqual(attach_outcomes('alternative',f,result,START.tz_localize('Asia/Tokyo')).outcome.tolist(),
                         [0,1,1,1])

    def test_gap_or_a_possible_unknown_cheaper_offer_is_not_a_negative(self):
        self.assertEqual(self.evidence([],polls=[]).outcome.tolist(),[-1]*4)
        self.assertEqual(self.evidence([offer('missing','10000','12h',text='条件は後で')]).outcome.tolist(),[-1]*4)
        # Different evidenced seat or ticket count is not a comparable offer.
        rows=[offer('seats','10000','12h',text='機材開放席 同時入場'),
              offer('count','10000','12h',text='条件は後で',quantity='1')]
        self.assertEqual(self.evidence(rows).outcome.tolist(),[0]*4)

    def test_first_price_absence_and_late_log_not_substituted(self):
        later=[self.a,listing('late',first_observed_at=START+pd.Timedelta(hours=12),price='8000')]
        self.assertEqual(self.evidence([offer('late','8000','2d')],future=later).outcome.tolist(),[-1]*4)
        self.assertEqual(self.evidence([offer('old_alias','8000','12h')],meta={}).outcome.tolist(),[-1]*4)

    def test_observation_time_in_first_api_quote_needs_same_poll_witness(self):
        first=offer('new','9000','12h')
        fields={**first['after'],'status_source':'event_api'}
        first['first_api_quote']={'schema_version':'first_active_api_quote_v1',
                                  'observed_at_utc':first['observed_at_utc'],'after':fields}
        actual=START+pd.Timedelta(hours=12)
        future=[self.a,listing('new',first_observed_at=actual,price='30000')]
        # The writer is late and the master has a changed price; only the
        # initial captured values can satisfy the first 24-hour window.
        first['observed_at_utc']=offer('new','30000','36h')['observed_at_utc']
        first['after']={**fields,'price':'30000'}
        self.assertEqual(self.evidence([first],future=future).outcome.tolist(),[-1]*4)
        polls=self.polls.copy()
        polls[12]={**polls[12],'api_active_count':1,'api_active_ids':['new'],
                   'api_ticket_keys':['shareCode','status','pricePerTicket','quantity','description']}
        result=self.evidence([first],future=future,polls=polls)
        self.assertEqual(result.outcome.tolist(),[1]*4)
        self.assertEqual(result.first_offer_savings.tolist(),[11000]*4)
        first['first_api_quote']['observed_at_utc']=polls[13]['observed_at_utc']
        self.assertEqual(self.evidence([first],future=future,polls=polls).outcome.tolist(),[-1]*4)

    def test_positive_can_survive_gap_but_not_certify_buy_proxy_amount(self):
        result=self.evidence([offer('first','17000','12h')],polls=[])
        self.assertEqual(result.outcome.tolist(),[1]*4)
        self.assertFalse(result.prefix_certified_for_buy_proxy.any())
        demand=result[['slot','event_id','ticket_id','horizon_days','observed_outcome_at']].assign(outcome=1)
        y=buy_labels(demand,result)
        self.assertEqual(y.true_alternative.tolist(),[-1]*4)
        self.assertEqual(y.first_offer_savings.notna().sum(),0)
        no_evidence=self.evidence([],polls=[])
        joined=buy_labels(demand,no_evidence)
        self.assertEqual(joined.observed_outcome_at.notna().sum(),0)

    def test_balanced_code_turnover_cannot_supply_positive_or_claim_no_offer(self):
        old=['original']+[f'old{i}' for i in range(11)]
        new=[f'new{i}' for i in range(12)]
        keys=['shareCode','status','pricePerTicket','quantity','description']
        polls=[{**row,'api_active_ids':old if hour<12 else new,
                'api_active_count':len(old),'api_ticket_keys':keys}
               for hour,row in enumerate(self.polls)]
        cheap=offer('new0','9000','12h')
        result,audit=alternatives(self.original,self.original,polls,[cheap],START,END,1,META)
        self.assertEqual(result.outcome.tolist(),[-1]*4)
        self.assertEqual(audit['balanced_code_turnover']['detected_first_polled_keys'],12)
        self.assertIn('unverified_arrival_identity_during_code_turnover',
                      audit['unresolved_source_rows_with_at_least_one_candidate_by_reason']['1'])
        # An independent later offer still certifies an arrival, but we cannot
        # certify it was the *first* for the buy proxy.
        result=self.evidence([cheap,offer('independent','15000','36h')],polls=polls)
        self.assertEqual(result.outcome.tolist(),[-1,1,1,1])
        self.assertEqual(result.first_offer_savings.dropna().tolist(),[5000]*3)
        self.assertFalse(result.prefix_certified_for_buy_proxy.any())
        # An actual expansion, rather than a balanced swap, is unaffected.
        expanded=[{**item,'api_active_ids':old+new,'api_active_count':len(old+new)} if h>=12 else item
                  for h,item in enumerate(polls)]
        self.assertEqual(self.evidence([cheap],polls=expanded).outcome.tolist(),[1]*4)

    def test_turnover_diagnostic_does_not_recreate_proved_aliases_or_returning_ids(self):
        old=set(str(i) for i in range(12))
        renamed={'copy'+i for i in old}
        empty_conflicts={'concert':set()}
        polls={'concert':{START:old,START+pd.Timedelta(hours=1):renamed,
                          START+pd.Timedelta(hours=2):old}}
        identity=lambda event,ticket:ticket
        undecided,report=unresolved_code_turnover(polls,empty_conflicts,identity,START,END)
        self.assertEqual(undecided,{('concert',i) for i in renamed})
        self.assertEqual([entry['first_poll_witness_for_keys'] for entry in report],[12,0])
        proved=lambda event,ticket:ticket.removeprefix('copy')
        self.assertEqual(unresolved_code_turnover(polls,empty_conflicts,proved,START,END),(set(),[]))

    def test_conflicting_complete_inventory_cannot_certify_absence_or_witness(self):
        positive=offer('new','9000','12h')
        positive['first_api_quote']={'schema_version':'first_active_api_quote_v1',
            'observed_at_utc':positive['observed_at_utc'],
            'after':{**positive['after'],'status_source':'event_api'}}
        extra={**self.polls[12],'api_active_count':1,'api_active_ids':['new'],
               'api_ticket_keys':['shareCode','status','pricePerTicket','quantity','description']}
        conflict=[*self.polls,extra]
        for rows in (conflict,list(reversed(conflict))):
            self.assertEqual(self.evidence([],polls=rows).outcome.tolist(),[-1]*4)
            self.assertEqual(self.evidence([positive],polls=rows).outcome.tolist(),[-1]*4)
        self.assertEqual(self.evidence([],polls=[*self.polls,self.polls[12]]).outcome.tolist(),[0]*4)

    def test_nonpublic_or_contradictory_quote_not_a_cheaper_offer(self):
        candidate=offer('new','9000','12h')
        candidate['after']['is_price_on_request']=True
        self.assertEqual(self.evidence([candidate]).outcome.tolist(),[-1]*4)
        candidate['after'].update(price='0',price_source='on_request')
        self.assertEqual(variant(candidate['after'])[1],float('inf'))
        self.assertEqual(self.evidence([candidate]).outcome.tolist(),[0]*4)

    def test_diagnostic_marks_known_cheaper_price_without_confirming_equivalence(self):
        candidate=offer('new','9000','12h','座席未定 同時入場')
        result, report=alternatives(self.original,self.original,self.polls,
                                    [candidate],START,END,1,META)
        self.assertEqual(result.outcome.tolist(),[-1]*4)
        self.assertEqual(report['dated_arrival_missing_term_patterns_excluding_explicitly_nonpublic_quote'],
                         {'seat_tier':1})
        self.assertEqual(report['unresolved_source_rows_with_at_least_one_candidate_by_reason']['1'],
                         {'observed_cheaper_missing_comparison_terms':1})

    def test_ambiguous_and_negated_handover_is_not_declared_compatible(self):
        _,_,method,_,_=qualified({'quantity':'2','raw_description':'郵送または手渡し'})
        self.assertIsNone(method)
        _,_,method,_,_=qualified({'quantity':'2','raw_description':'同行不可'})
        self.assertIsNone(method)

    def test_only_action_bound_dates_count_and_dispatch_terms_stay_distinct(self):
        def result(delivery='',text=''):
            return qualified({'delivery_method':delivery,'raw_description':text,'quantity':2})[2:4]
        self.assertEqual(result('公演日7日前までに郵送'),('mail','by_event_minus_7'))
        self.assertEqual(result('公演日の7日前に発送', '郵送いたします'),('mail','on_event_minus_7'))
        self.assertEqual(result('郵送','当日中に受取評価をお願いします'),('mail',None))
        self.assertEqual(result('当日手渡し','入金後にご連絡します'),('hand','at_performance'))
        self.assertEqual(result('前日または当日手渡し'),('hand',None))
        self.assertEqual(result('', '同行者登録をお願いします'),(None,None))

    def test_pending_seat_and_post_origin_details_do_not_certify(self):
        field={'raw_description':'アリーナの可能性。座席未定。同時入場','quantity':2}
        self.assertIsNone(qualified(field)[1])
        self.original['content_checked_at']=START+pd.Timedelta(seconds=1)
        row=self.evidence([offer('cheaper','15000','12h')])
        self.assertEqual(row.outcome.tolist(),[-1]*4)

    def test_other_show_under_same_tour_and_missing_performance(self):
        different=offer('other_show','9000','3h')
        different['after']['perf_time']='20:00'
        self.assertEqual(self.evidence([different]).outcome.tolist(),[0]*4)
        unset=offer('missing_show','9000','4h')
        del unset['after']['venue']
        # A final price/venue row cannot manufacture first-show provenance.
        final=[self.a,listing('missing_show',first_observed_at=START+pd.Timedelta(hours=4),venue='venue')]
        self.assertEqual(self.evidence([unset],future=final).outcome.tolist(),[-1]*4)

    def test_performance_can_be_recovered_only_from_exact_first_poll(self):
        event_time=START+pd.Timedelta(hours=12)
        first=offer('dated','9000','12h')
        first['after'].pop('venue')
        first['after']['public_event_id']='verified-tour'
        witness=listing('dated',raw_description='アリーナ席 同時入場',
                first_observed_at=event_time,last_observed_at=event_time,state_checked_at=event_time,
                identity_first_observed_at=event_time,public_event_id='verified-tour',
                status_source='event_api',venue='venue',price='9000',
                content_checked_at=pd.NaT,description_checked_at=pd.NaT)
        self.assertEqual(self.evidence([first],future=[self.a,witness]).outcome.tolist(),[1]*4)
        self.assertEqual(self.evidence([first],future=[self.a,dict(witness,
                content_checked_at=event_time+pd.Timedelta(seconds=1))]).outcome.tolist(),[-1]*4)
        self.assertEqual(self.evidence([first],future=[self.a,dict(witness,
                state_checked_at=event_time+pd.Timedelta(seconds=1))]).outcome.tolist(),[-1]*4)
        self.assertEqual(self.evidence([first],future=[self.a,witness,dict(witness,venue='other')]).outcome.tolist(),[-1]*4)

    def test_partial_development_can_only_label_mature_horizons(self):
        horizon=START+pd.Timedelta(days=3)
        final=self.original
        with self.assertRaisesRegex(ValueError,'seven-day'):
            alternatives(self.original,final,self.polls,[],START,horizon,1,META)
        data,audit=alternatives(self.original,final,self.polls,[],START,horizon,1,META,
                                allow_partial_diagnostic=True)
        self.assertEqual(data.outcome.tolist(),[0,0,-1,-1])
        self.assertEqual(audit['reasons']['7'],{'horizon_not_mature':1})


if __name__=='__main__':
    unittest.main()
