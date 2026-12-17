import unittest

from probe_public_terms import confirmed_active, detail_totals, enrichability, report_rows, sample_points


WHEN='2026-12-03T15:00:00+00:00'
OFFER={'eventId':'event','shareCode':'offer','dateId':'one','status':'active',
       'eventDate':'2026-12-26','eventStartTime':'17:00','venue':'hall',
       'quantity':2,'pricePerTicket':12000,'deliveryMethod':'同時入場','description':'本文予告'}


class PublicQuoteProbe(unittest.TestCase):
    def test_audits_field_presence_without_confusing_it_with_equivalence(self):
        f=report_rows([OFFER],'slug','event',WHEN)
        self.assertEqual(f['usable_after_local_serialization']['performance'],1)
        self.assertEqual(f['usable_after_local_serialization']['seat_tier'],0)
        self.assertEqual(f['usable_after_local_serialization']['all_terms_and_public_quote'],0)
        f=report_rows([{**OFFER,'description':'アリーナ席 同時入場','isPriceOnRequest':True}],
                      'slug','event',WHEN)
        self.assertEqual(f['usable_after_local_serialization']['seat_tier'],1)
        self.assertEqual(f['usable_after_local_serialization']['public_unit_quote'],0)

    def test_probe_filters_and_deduplicates_by_public_key_only(self):
        active=confirmed_active([OFFER,OFFER,{**OFFER,'status':'sold'}],'event',3)
        self.assertEqual(len(active),1)
        with self.assertRaisesRegex(ValueError,'identity'):
            confirmed_active([{**OFFER,'eventId':'another'}],'event',1)
        with self.assertRaisesRegex(ValueError,'bounded'):
            confirmed_active([OFFER,OFFER],'event',1)

    def test_detail_can_add_evidence_but_must_be_same_active_id(self):
        other={**OFFER,'description':'アリーナ席 同時入場'}
        matched=enrichability(OFFER,'slug','event',WHEN,lambda _:other)
        self.assertIn('seat_tier',matched['gained_comparison_fields'])
        other['shareCode']='another'
        nonmatch=enrichability(OFFER,'slug','event',WHEN,lambda _:other)
        self.assertEqual(nonmatch['status'],'not_verified_same_active_listing')

    def test_detail_yield_never_promotes_changed_price(self):
        enriched={**OFFER,'description':'アリーナ席 同時入場'}
        same=enrichability(OFFER,'slug','event',WHEN,lambda _:enriched)
        shifted=enrichability(OFFER,'slug','event',WHEN,lambda _:{**enriched,'pricePerTicket':9000})
        result=detail_totals([same,shifted])
        self.assertEqual(result['gained_by_field'],{'seat_tier':2})
        self.assertEqual(result['now_full_with_no_observed_conflict'],1)
        self.assertEqual(sample_points(24,4),[0,7,15,23])
        self.assertEqual(sample_points(2,4),[0,1])
