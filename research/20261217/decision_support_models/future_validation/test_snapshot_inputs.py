import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from snapshot_inputs import canonical_frame, identity_map, load_raw, prepare_snapshot, pair_identities
from observation import demand_label, covered, read_snapshot, observed_arrival_price, inventory_poll_complete
from import_evidence import import_evidence


def row(ticket, **kwargs):
    result = dict(event_id='e', ticket_id=ticket, created_at_unix='', status='listing',
                  first_observed_at=pd.Timestamp('2026-09-27 09:00'),
                  last_observed_at=pd.Timestamp('2026-09-27 10:00'), sold_at=pd.NaT,
                  source_file='a_master.csv', first_observed_source='scrape_observed',
                  canonical_ticket_id='', observation_state='active')
    result.update(kwargs)
    return result


class InputTests(unittest.TestCase):
    def test_inventory_contract_is_separate_from_anonymous_sale_classification(self):
        start = pd.Timestamp('2026-09-27 09:00')
        records = [dict(event_id='e', schema_version='event_poll_v2', complete=False,
            api_fetch_complete=True, api_active_count=1, api_active_ids=['a'],
            api_ticket_keys=['shareCode','status','pricePerTicket','quantity','description'],
            unresolved_sold_count=50, identity_uncertain=True,
            observed_at_utc=str(t)) for t in pd.date_range('2026-09-27',periods=25,freq='h',tz='UTC')]
        self.assertTrue(covered(records,'e',start,start+pd.Timedelta(days=1),purpose='inventory'))
        self.assertFalse(covered(records,'e',start,start+pd.Timedelta(days=1)))
        for alteration in [dict(api_active_ids=['a','a']), dict(api_active_count=2),
                           dict(api_fetch_complete=False),dict(api_ticket_keys=[]),
                           dict(public_status_checks={'active':1})]:
            self.assertFalse(inventory_poll_complete(dict(records[0],**alteration)))
        self.assertFalse(covered(records[:8]+records[12:],'e',start,start+pd.Timedelta(days=1),purpose='inventory'))

    def test_alias_chain_does_not_triple_count_or_reset_first_seen(self):
        frame = pd.DataFrame([row('a', observation_state='alias', canonical_ticket_id='b'),
            row('b', observation_state='alias', canonical_ticket_id='c'),
            row('c', first_observed_source='public_alias_observed',
                first_observed_at=pd.Timestamp('2026-09-27 09:50'))])
        result = canonical_frame(frame)
        self.assertEqual(result.ticket_id.tolist(), ['c'])
        self.assertEqual(result.iloc[0].first_observed_at, pd.Timestamp('2026-09-27 09:00'))
        self.assertEqual(result.iloc[0].first_observed_source, 'scrape_observed')

    def test_future_alias_only_joins_labels_and_does_not_change_source_features(self):
        source = pd.DataFrame([row('old', price='10000')])
        target = pd.DataFrame([row('old', observation_state='alias', canonical_ticket_id='new'),
                               row('new', status='sold', price='8000')])
        common = identity_map([source, target])
        a, b = canonical_frame(source, common), canonical_frame(target, common)
        self.assertEqual(a.logical_id.tolist(), b.logical_id.tolist())
        self.assertEqual(a.price.tolist(), ['10000'])
        self.assertEqual(a.ticket_id.tolist(), ['old'])

    def test_shared_artist_and_legacy_creation_duplicates_are_one_ticket(self):
        frame = pd.DataFrame([row('a', created_at_unix='123'), row('b', created_at_unix='123'),
                              row('b', created_at_unix='123', source_file='b_master.csv')])
        self.assertEqual(len(canonical_frame(frame)), 1)

    def test_different_events_and_unlinked_ids_remain_separate(self):
        f = pd.DataFrame([row('a'), row('b'), row('a', event_id='other')])
        self.assertEqual(len(canonical_frame(f)), 3)

    def test_unresolved_alias_is_not_an_active_ticket(self):
        self.assertEqual(len(canonical_frame(pd.DataFrame([
            row('old', observation_state='alias', canonical_ticket_id='missing')]))), 0)

    def test_unproven_identity_start_is_not_a_proven_new_scrape(self):
        f = pd.DataFrame([row('a', identity_first_observed_at=pd.Timestamp('2026-09-26'))])
        result = canonical_frame(f).iloc[0]
        self.assertEqual(result.first_observed_at, pd.Timestamp('2026-09-26'))
        self.assertEqual(result.first_observed_source, 'identity_origin_unknown')

    def test_uncertain_unavailability_is_not_an_outcome(self):
        start = pd.Timestamp('2026-09-27')
        for state in ['absent_unknown', 'absent_unverified', 'inactive', 'paused', 'expired', '']:
            later = pd.Series(row('a', observation_state=state,
                last_observed_at=start+pd.Timedelta(days=2)))
            self.assertEqual(demand_label(None, later, start, 1), -1)
        later = pd.Series(row('a', observation_state='', status='deleted',
                             last_observed_at=start+pd.Timedelta(hours=1)))
        self.assertEqual(demand_label(None, later, start, 1), -1)
        later['observation_state'] = 'deleted_confirmed'
        self.assertEqual(demand_label(None, later, start, 1), 2)

    def test_utc_log_compares_to_jst_landmark_and_api_only_is_not_full_evidence(self):
        start = pd.Timestamp('2026-09-27 09:00')
        records = [{'event_id':'e', 'complete':True, 'observed_at':'2026-09-27 00:00',
            'observed_at_utc':str(t)} for t in pd.date_range('2026-09-27', periods=25, freq='h', tz='UTC')]
        self.assertTrue(covered(records, 'e', start, start+pd.Timedelta(days=1)))
        for record in records:
            record.update(complete=False, api_fetch_complete=True)
        self.assertFalse(covered(records, 'e', start, start+pd.Timedelta(days=1)))

    def test_arrival_price_does_not_use_future_price_or_changed_text(self):
        start = pd.Timestamp('2026-09-27 09:00')
        candidate = pd.Series(row('a', price='5000', quantity=2, raw_description='same'))
        records = {('e', 'a'): [{'observed_at_utc':'2026-09-27T01:00:00Z',
            'after': {'observation_state':'active', 'quantity':'2', 'price':'9000', 'raw_description':'same'}}]}
        self.assertEqual(observed_arrival_price(candidate, records, start, start+pd.Timedelta(days=1)), 9000)
        candidate['raw_description'] = 'changed'
        self.assertTrue(pd.isna(observed_arrival_price(candidate, records, start, start+pd.Timedelta(days=1))))
        self.assertTrue(pd.isna(observed_arrival_price(candidate, {}, start, start+pd.Timedelta(days=1))))

    def test_normalized_copy_retains_alias_evidence_and_does_not_mutate_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'source'; source.mkdir()
            frame = pd.DataFrame([row('a', observation_state='alias', canonical_ticket_id='b'), row('b')])
            frame.drop(columns='source_file').to_csv(source/'a_master.csv', index=False)
            before = (source/'a_master.csv').read_bytes()
            staged = prepare_snapshot(source, root/'stage')
            self.assertEqual(before, (source/'a_master.csv').read_bytes())
            self.assertEqual(read_snapshot(staged).ticket_id.tolist(), ['b'])
            mapping = pair_identities([staged])
            self.assertEqual(mapping['e|ticket:a'], mapping['e|ticket:b'])

    def test_proven_utc_converts_only_new_fields_and_rejects_hash_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            f = pd.DataFrame([row('a', first_observed_at='2026-09-04 19:00',
                                  last_observed_at='2026-10-01 03:00')])
            path = folder/'a_master.csv'; f.to_csv(path, index=False)
            manifest = {'csv_hashes': {'a_master.csv':hashlib.sha256(path.read_bytes()).hexdigest()},
                'evidence_hashes':{}, 'naive_observation_timezone':'UTC',
                'timezone_proven_from':'2026-09-24T00:00:00Z'}
            (folder/'snapshot_evidence.json').write_text(json.dumps(manifest), encoding='utf-8')
            values = load_raw(folder)
            self.assertEqual(values.iloc[0].last_observed_at, pd.Timestamp('2026-10-01 12:00'))
            self.assertEqual(values.iloc[0].first_observed_at, pd.Timestamp('2026-09-04 19:00'))
            path.write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'changed'):
                load_raw(folder)

    def test_import_refuses_csv_mismatch_without_writing_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); (folder/'a_master.csv').write_text('local')
            with patch('import_evidence.subprocess.check_output', side_effect=[b'commit', b'a_master.csv', b'remote']):
                with self.assertRaisesRegex(ValueError, 'CSV differs'):
                    import_evidence(Path('clone'), 'ref', folder)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ['a_master.csv'])


if __name__ == '__main__':
    unittest.main()
