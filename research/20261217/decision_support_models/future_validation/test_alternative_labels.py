"""Row-wise strict uncertainty oracle and evidence regressions, not production."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from alternative_labels import AlternativeLabels
from observation import covered, observed_arrival_price, arrival_records, arrival_uncertainty_bounds


class QuietProgress:
    def phase(self, *args): pass
    def update(self, *args): pass


FIELDS = ['quantity', 'ticket_type', 'name_type', 'semantic_seat_level',
          'semantic_row_position', 'semantic_visibility']


def reference(frame, candidates, arrivals, sightings, records, moment, h):
    candidates = candidates.copy()
    deadline = moment+pd.Timedelta(days=h)
    candidates['arrival_price'] = [observed_arrival_price(c, sightings, moment, deadline)
                                   for _, c in candidates.iterrows()]
    by_ticket = arrivals.set_index('ticket_id')
    labels, savings = [], []
    for _, row in frame.iterrows():
        c = candidates[candidates.event_id.eq(row.event_id)].copy()
        provenance = by_ticket.get('first_observed_source', pd.Series('', index=by_ticket.index))
        reliable = c.ticket_id.map(provenance).eq('scrape_observed')
        observed = c.ticket_id.map(by_ticket.first_observed_at)
        created = c.ticket_id.map(by_ticket.get('created_at_unix', pd.Series('', index=by_ticket.index)))
        created = pd.to_datetime(pd.to_numeric(created, errors='coerce'), unit='ms', utc=True).dt.tz_convert('Asia/Tokyo').dt.tz_localize(None)
        c = c[reliable & (created.isna() | created.gt(moment)) & observed.gt(moment) & observed.le(deadline)].copy()
        threshold = row.price-max(2000, row.price*.05)
        unresolved = False
        for _, offer in c[c.arrival_price.isna()].iterrows():
            origin = offer.copy()
            origin['first_observed_at'] = by_ticket.loc[offer.ticket_id, 'first_observed_at']
            origin['first_observed_source'] = by_ticket.loc[offer.ticket_id, 'first_observed_source']
            quantity = pd.to_numeric(row.quantity, errors='coerce')
            unresolved |= threshold > 0 and any((qty is None or pd.isna(quantity) or qty == quantity) and floor <= threshold
                for qty, floor in arrival_uncertainty_bounds(origin, sightings, moment, deadline))
        for col in FIELDS:
            c = c[c[col].fillna('__missing__').astype(str).eq(str(row[col]))]
        c = c[c.arrival_price.le(row.price-max(2000, row.price*.05))]
        complete = covered(records, row.event_id, moment, deadline)
        label = 1 if len(c) else (0 if complete and not unresolved else -1)
        if pd.notna(row.performance_at) and row.performance_at < deadline:
            label = -1
        labels.append(label)
        savings.append(max(0., row.price-c.arrival_price.min()) if len(c) else 0.)
    return labels, savings


def fixture():
    rng = np.random.default_rng(27)
    moment = pd.Timestamp('2026-09-27 09:00')
    candidates, arrivals, sightings = [], [], {}
    for i in range(90):
        ticket = f'c{i}'
        event = f'e{i%3}'
        desc = f'text {i}'
        values = [str(rng.integers(0, 3)) for _ in FIELDS]
        candidate = dict(ticket_id=ticket, event_id=event, raw_description=desc,
                         **dict(zip(FIELDS, values)))
        if i%7 == 0: candidate['name_type'] = np.nan
        if i%11 == 0: candidate['name_type'] = '__missing__'
        candidates.append(candidate)
        observed = moment+pd.Timedelta(hours=int(rng.choice([0, 1, 24, 25, 72, 73, 168, 169])))
        created = '' if i%3 else (observed.tz_localize('Asia/Tokyo').value//10**6)
        if i%13 == 0: created = moment.tz_localize('Asia/Tokyo').value//10**6
        arrivals.append(dict(ticket_id=ticket, first_observed_at=observed,
                             first_observed_source='scrape_observed' if i%8 else 'historical',
                             created_at_unix=created))
        if i%6:
            sightings[(event, ticket)] = [dict(observed_at_utc=observed.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                after=dict(raw_description=desc if i%10 else 'changed', observation_state='active',
                           quantity=candidate['quantity'], price=int(rng.choice([8000, 12000, 14000, 60000]))))]
    frame = pd.DataFrame(candidates[:36]).copy()
    frame['price'] = [10000., 14000., 80000.]*12
    frame['performance_at'] = [moment+pd.Timedelta(days=2), moment+pd.Timedelta(days=8), pd.NaT]*12
    records = [dict(event_id='e0', complete=True, observed_at=str(t))
               for t in pd.date_range(moment, moment+pd.Timedelta(days=7), freq='h')]
    return frame, pd.DataFrame(candidates), pd.DataFrame(arrivals), sightings, records, moment


class AlternativeTests(unittest.TestCase):
    def test_first_opportunity_and_hindsight_best_are_kept_distinct(self):
        moment=pd.Timestamp('2026-10-27')
        candidate=dict(ticket_id='new',event_id='e',raw_description='same',
                       **{f:'same' for f in FIELDS})
        frame=pd.DataFrame([dict(candidate,price=20000.,performance_at=pd.NaT)])
        first=moment+pd.Timedelta(hours=1)
        arrivals=pd.DataFrame([dict(ticket_id='new',event_id='e',first_observed_at=first,
                                    first_observed_source='scrape_observed',created_at_unix='')])
        sightings={('e','new'):[dict(observed_at_utc=t.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                after=dict(raw_description='same',quantity='same',observation_state='active',price=p))
                for t,p in [(first,17000.),(first+pd.Timedelta(hours=2),10000.)]]}
        labeler=AlternativeLabels(pd.DataFrame([candidate]),arrivals,sightings,[],moment,FIELDS,2000,.05,QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1),([1],[10000.]))
        evidence=labeler.opportunities['1'][0]
        self.assertEqual(evidence['first_alternative_observed_at'],str(first))
        self.assertEqual(evidence['first_alternative_savings'],3000.)
        self.assertEqual(evidence['best_alternative_savings'],10000.)

    def test_unknown_price_blocks_only_quantities_proven_possible(self):
        moment = pd.Timestamp('2026-09-27 09:00')
        first = moment + pd.Timedelta(hours=1)
        frame = pd.DataFrame([dict(ticket_id='s', event_id='e', price=20000., performance_at=pd.NaT,
                                  **{f:'same' for f in FIELDS}) for _ in range(3)])
        frame['quantity'] = [1,2,np.nan]
        arrivals = pd.DataFrame([dict(ticket_id='new', event_id='e', first_observed_at=first,
                                     first_observed_source='scrape_observed', created_at_unix='')])
        proof = dict(observed_at_utc=first.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                     after=dict(observation_state='active', price=0, quantity=1))
        records = [dict(event_id='e', complete=True, observed_at=str(t)) for t in pd.date_range(moment,moment+pd.Timedelta(days=1),freq='h')]
        labeler = AlternativeLabels(frame.iloc[:0], arrivals, {('e','new'):[proof]},
                                    records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1)[0], [-1,0,-1])
        proof['after']['quantity'] = ''
        labeler = AlternativeLabels(frame.iloc[:0], arrivals, {('e','new'):[proof]},
                                    records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1)[0], [-1,-1,-1])
    def test_known_expensive_dropped_offer_only_blocks_when_it_could_be_cheaper(self):
        moment = pd.Timestamp('2026-09-27 09:00')
        first = moment + pd.Timedelta(hours=1)
        frame = pd.DataFrame([dict(ticket_id='s', event_id='e', price=price,
                                  performance_at=pd.NaT, **{f:'same' for f in FIELDS})
                              for price in [12000., 52000., 60000.]])
        arrivals = pd.DataFrame([dict(ticket_id='new', event_id='e', first_observed_at=first,
                                     first_observed_source='scrape_observed', created_at_unix='')])
        proof = dict(observed_at_utc=first.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                     after=dict(observation_state='active', price=50000))
        records = [dict(event_id='e', complete=True, observed_at=str(t))
                   for t in pd.date_range(moment, moment+pd.Timedelta(days=1), freq='h')]
        sightings = {('e','new'):[proof]}
        labeler = AlternativeLabels(frame.iloc[:0], arrivals, sightings, records, moment,
                                    FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1)[0], [0, 0, -1])
        frame.loc[1,'price'] = 50000/.95  # Exact cheaper threshold stays uncertain.
        self.assertEqual(labeler.for_horizon(frame,1)[0], [0, -1, -1])
        # A zero without on-request proof, missing early evidence, or a
        # cheaper observed alias price prevents a certified negative.
        for initial in [dict(proof, after=dict(observation_state='active', price=0)),
                        dict(proof, observed_at_utc=(first+pd.Timedelta(days=2)).tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat())]:
            labeler = AlternativeLabels(frame.iloc[:0], arrivals, {('e','new'):[initial]},
                                        records, moment, FIELDS, 2000, .05, QuietProgress())
            self.assertEqual(labeler.for_horizon(frame,1)[0], [-1,-1,-1])
        cheap = dict(proof, observed_at_utc=(first+pd.Timedelta(hours=1)).tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                     after=dict(observation_state='active', price=8000))
        labeler = AlternativeLabels(frame.iloc[:0], arrivals, {('e','new'):[proof,cheap]},
                                    records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1)[0], [-1,-1,-1])
        frame['price'] = [1999., 2000., 2001.]
        labeler = AlternativeLabels(frame.iloc[:0], arrivals, {}, records, moment,
                                    FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1)[0], [0,0,-1])
        # A structural price boundary does not bypass the coverage gate.
        labeler = AlternativeLabels(frame.iloc[:0], arrivals, {}, [], moment,
                                    FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1)[0], [-1,-1,-1])

    def test_arrival_evidence_joins_only_explicit_event_scoped_aliases(self):
        records = [dict(ticket_id='old', observed_at_utc='2026-09-28T00:00:00Z',
                        after=dict(event_id='e', observation_state='active', price=10000))]
        identities = {'e|ticket:old':'physical-e', 'e|ticket:new':'physical-e',
                      'other|ticket:new':'physical-other', 'e|ticket:unlinked':'separate'}
        with patch('observation.Path.exists', return_value=True), \
                patch('observation.read_records', return_value=iter(records)):
            resolved = arrival_records('unused', identities)
        self.assertEqual(resolved[('e','new')], records)
        self.assertEqual(resolved[('e','new')][0]['ticket_id'], 'old')
        self.assertNotIn(('other','new'), resolved)
        self.assertNotIn(('e','unlinked'), resolved)

    def test_proven_unpriced_offer_does_not_poison_priced_negatives(self):
        moment = pd.Timestamp('2026-09-27 09:00')
        first = moment + pd.Timedelta(hours=1)
        frame = pd.DataFrame([dict(ticket_id='source', event_id='e', price=12000.,
                                  performance_at=pd.NaT, **{f:'same' for f in FIELDS})])
        arrivals = pd.DataFrame([dict(ticket_id='new', event_id='e', first_observed_at=first,
                                     first_observed_source='scrape_observed', created_at_unix='')])
        initial = dict(observation_state='active', price=0, price_source='on_request',
                       is_price_on_request='True',
                       identity_first_observed_at=first.tz_localize('Asia/Tokyo').tz_convert('UTC').tz_localize(None).isoformat())
        record = dict(observed_at_utc=(first + pd.Timedelta(seconds=1)).tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                      after=initial)
        records = [dict(event_id='e', complete=True, observed_at=str(t))
                   for t in pd.date_range(moment, moment+pd.Timedelta(days=7), freq='h')]
        cases = [('proven', {}, [record], 0),
                 ('false-string', {'is_price_on_request':'False'}, [record], -1),
                 ('missing-price-source', {'price_source':''}, [record], -1),
                 ('invalid-price', {'price':None}, [record], -1),
                 ('positive-price', {'price':45000}, [record], -1),
                 ('unknown-state', {'observation_state':'unknown'}, [record], -1),
                 ('no-proof', {}, [], -1),
                 ('later-price', {}, [record, dict(observed_at_utc=(first+pd.Timedelta(hours=1)).tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                                                 after=dict(initial, price=5000, price_source='public_detail'))], -1),
                 ('wrong-discovery', {'identity_first_observed_at':'2026-09-26 00:00:00'}, [record], -1)]
        for name, changes, sightings, expected in cases:
            with self.subTest(case=name):
                evidence = [dict(r, after=dict(r['after'], **changes)) for r in sightings]
                labeler = AlternativeLabels(frame.iloc[:0], arrivals, {('e','new'): evidence},
                                            records, moment, FIELDS, 2000, .05, QuietProgress())
                for h in [1,3,5,7]:
                    self.assertEqual(labeler.for_horizon(frame,h)[0], [expected])
                    self.assertEqual(labeler.audit[str(h)]['explicit_price_on_request_excluded'], int(expected == 0))
        # An unpriced offer is never itself labelled as cheaper/positive.
        labeler = AlternativeLabels(frame.iloc[:0], arrivals, {('e','new'):[record]},
                                    [], moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(labeler.for_horizon(frame,1)[0], [-1])

    def test_dropped_new_candidate_blocks_inventory_negative(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        arrivals['event_id'] = arrivals.ticket_id.map(candidates.set_index('ticket_id').event_id)
        arrivals.loc[arrivals.ticket_id.eq('c1'), ['event_id','first_observed_at']] = ['e0',moment+pd.Timedelta(hours=1)]
        empty = candidates.iloc[:0]
        indexed = AlternativeLabels(empty,arrivals,sightings,records,moment,FIELDS,2000,.05,QuietProgress())
        self.assertEqual(indexed.for_horizon(frame[frame.event_id.eq('e0')],1)[0],[-1]*len(frame[frame.event_id.eq('e0')]))

    def test_missing_creation_times_with_strict_numpy_errors(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        for values in ['', 'mixed']:
            with self.subTest(values=values):
                current = arrivals.copy()
                if values == '':
                    current['created_at_unix'] = ''
                expected = reference(frame, candidates, current, sightings, records, moment, 1)
                before = np.geterr()
                with np.errstate(over='raise', invalid='raise'):
                    indexed = AlternativeLabels(candidates, current, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())
                    self.assertEqual(indexed.for_horizon(frame, 1), expected)
                self.assertEqual(np.geterr(), before)

    def test_present_out_of_range_creation_time_is_not_missing(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        arrivals.loc[0, 'created_at_unix'] = '10000000000000000'
        with self.assertRaises((ValueError, OverflowError)):
            AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())

    def test_loader_metadata_is_not_copied_for_each_label_or_mutated(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        frame.attrs['collection_records'] = [{'large': list(range(100))} for _ in range(30)]
        candidates.attrs['collection_records'] = frame.attrs['collection_records']
        original_attrs = dict(frame.attrs)
        indexed = AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(indexed.candidates.attrs, {})
        expected_frame, expected_candidates = frame.copy(), candidates.copy()
        expected_frame.attrs = {}; expected_candidates.attrs = {}
        self.assertEqual(indexed.for_horizon(frame,1), reference(expected_frame,expected_candidates,arrivals,sightings,records,moment,1))
        self.assertEqual(frame.attrs, original_attrs)
        self.assertEqual(candidates.attrs, original_attrs)

    def test_exact_price_threshold_unknown_price_and_missing_asymmetry(self):
        moment = pd.Timestamp('2026-09-27 09:00')
        observed = moment+pd.Timedelta(days=1)
        candidate = dict(ticket_id='c', event_id='e', raw_description='same',
                         **{c:'same' for c in FIELDS})
        candidates = pd.DataFrame([candidate])
        arrivals = pd.DataFrame([dict(ticket_id='c', first_observed_at=observed,
                                     first_observed_source='scrape_observed', created_at_unix='')])
        sightings = {('e','c'):[dict(observed_at_utc=observed.tz_localize('Asia/Tokyo').tz_convert('UTC').isoformat(),
                                    after=dict(raw_description='same', observation_state='active', quantity='same', price=10000))]}
        records = [dict(event_id='e', complete=True, observed_at=str(t))
                   for t in pd.date_range(moment, observed, freq='h')]
        frame = pd.DataFrame([dict(candidate, price=12000., performance_at=pd.NaT),
                              dict(candidate, price=11999., performance_at=pd.NaT)])
        indexed = AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(indexed.for_horizon(frame,1), ([1,0], [2000.,0.]))
        indexed = AlternativeLabels(candidates, arrivals, {}, records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(indexed.for_horizon(frame,1)[0], [-1,-1])
        candidates['name_type'] = np.nan
        frame['name_type'] = [np.nan, '__missing__']
        indexed = AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(indexed.for_horizon(frame,1), reference(frame,candidates,arrivals,sightings,records,moment,1))

    def test_indexed_matches_original_rules_for_all_horizons(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        before = candidates.copy(deep=True)
        indexed = AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())
        for h in [1, 3, 5, 7]:
            with self.subTest(horizon=h):
                expected = reference(frame, candidates, arrivals, sightings, records, moment, h)
                actual = indexed.for_horizon(frame, h)
                self.assertEqual(actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])
        pd.testing.assert_frame_equal(before, candidates)

    def test_empty_candidates_and_coverage_keep_unknown_vs_negative(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        empty = candidates.iloc[:0]
        indexed = AlternativeLabels(empty, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())
        self.assertEqual(indexed.for_horizon(frame, 1), reference(frame, empty, arrivals, sightings, records, moment, 1))

    def test_coverage_evaluated_once_per_event_and_horizon(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        indexed = AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())
        with patch('alternative_labels.covered', wraps=covered) as check:
            indexed.for_horizon(frame, 1)
            indexed.for_horizon(frame, 1)
            self.assertEqual(check.call_count, frame.event_id.nunique())

    def test_ambiguous_arrival_ticket_ids_are_fatal(self):
        frame, candidates, arrivals, sightings, records, moment = fixture()
        arrivals = pd.concat([arrivals, arrivals.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'Ambiguous arrival'):
            AlternativeLabels(candidates, arrivals, sightings, records, moment, FIELDS, 2000, .05, QuietProgress())


if __name__ == '__main__': unittest.main()
