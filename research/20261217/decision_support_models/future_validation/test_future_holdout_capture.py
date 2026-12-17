from datetime import date
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from capture_future_holdout import (API, CHANGES, api_tree_entries, collect_snapshot, dated_files,
                                     first_sightings_by_day)
from holdout_endpoint_audit import fresh_active, price_readiness


class FutureHoldoutCaptureTest(unittest.TestCase):
    def test_pinned_api_tree_rejects_incomplete_or_wrong_objects(self):
        commit, root, data, blob = [n * 40 for n in 'abcd']
        mocks = {f'{API}/git/commits/{commit}': {'sha': commit, 'tree': {'sha': root}},
                 f'{API}/git/trees/{root}': {'sha': root, 'truncated': False, 'tree': [
                     {'path': 'data', 'type': 'tree', 'mode': '040000', 'sha': data}]},
                 f'{API}/git/trees/{data}': {'sha': data, 'truncated': False, 'tree': [
                     {'path': 'a_master.csv.gz', 'type': 'blob', 'mode': '100644', 'sha': blob}]}}
        self.assertEqual(api_tree_entries(commit, lambda address: json.dumps(mocks[address])),
                         {'a_master.csv.gz': blob})
        mocks[f'{API}/git/trees/{data}']['truncated'] = True
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            api_tree_entries(commit, lambda address: json.dumps(mocks[address]))

    def test_refuses_a_calendar_day_or_a_segment_gap(self):
        start, end = date(2026, 11, 12), date(2026, 11, 13)
        with self.assertRaisesRegex(ValueError, 'Missing dated evidence'):
            dated_files(['ticket_changes_20261112_001.jsonl'], CHANGES, start, end)
        with self.assertRaisesRegex(ValueError, 'Non-contiguous'):
            dated_files(['ticket_changes_20261112_001.jsonl', 'ticket_changes_20261112_003.jsonl'],
                        CHANGES, start, start)

    def test_snapshot_is_exact_and_does_not_claim_arrival_coverage(self):
        csv = b'ticket_id,last_observed_at\na,2026-11-12 08:00:00\n'
        poll = json.dumps({'observed_at_timezone': 'UTC',
                           'observed_at_utc': '2026-11-12T08:00:00Z'}).encode() + b'\n'
        data = {'act_master.csv.gz': gzip.compress(csv), 'observation_20261112.jsonl': poll}
        day = date(2026, 11, 12)
        with TemporaryDirectory() as path:
            target = Path(path) / 'copy'
            manifest = collect_snapshot(target, 'a' * 40, data, data.__getitem__, day, day, 1)
            self.assertEqual((target / 'act_master.csv').read_bytes(), csv)
            self.assertEqual(manifest['arrival_scope'], 'not_imported')
            self.assertFalse((target / 'arrival_evidence.jsonl').exists())
            with self.assertRaises(FileExistsError):
                collect_snapshot(target, 'a' * 40, data, data.__getitem__, day, day, 1)

    def test_first_sightings_use_flag_not_every_row(self):
        data = b'{"newly_observed_id":false}\n{"newly_observed_id":true,"ticket_id":"a","observed_at_utc":"2026-11-12T08:00:00Z","after":{"price":123}}\n'
        rows = first_sightings_by_day(['ticket_changes_20261112_001.jsonl'], lambda _: data)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['after']['price'], 123)

    def test_streaming_materialization_keeps_first_api_quote_separate(self):
        first={'schema_version':'first_active_api_quote_v1','observed_at_utc':'2026-11-12T08:00:00Z',
               'after':{'event_id':'event','price':100}}
        record={'newly_observed_id':True,'ticket_id':'a','observed_at_utc':'2026-11-12T08:12:00Z',
                'after':{'event_id':'event','price':200},'first_api_quote':first}
        rows=first_sightings_by_day(['ticket_changes_20261112_001.jsonl'],
                                   lambda _:(json.dumps(record)+'\n').encode())
        self.assertEqual(rows[0]['first_api_quote'],first)
        self.assertEqual(rows[0]['after']['price'],200)

    def test_price_selection_requires_fresh_listings_and_proven_sale(self):
        start = pd.Timestamp('2026-11-12 16:32')
        end = start + pd.Timedelta(days=7)
        source = pd.DataFrame({'ticket_id': ['a', 'b', 'c'], 'logical_id': ['a', 'b', 'c'],
            'perf_date': ['2026-11-30'] * 3, 'perf_time': ['19:00'] * 3,
            'last_observed_at': [start, start, start-pd.Timedelta(hours=4)],
            'status': ['listing']*3, 'observation_state': ['active']*3,
            'price': ['6000']*3, 'quantity': ['1']*3, 'raw_description': ['ticket']*3})
        target = pd.DataFrame({'status': ['sold']*3, 'observation_state': ['sold_confirmed']*3,
            'sold_at_source': ['transition_observed', 'bootstrap', 'transition_observed'],
            'sold_at': [start+pd.Timedelta(days=1)]*3, 'price': ['4500']*3,
            'quantity': ['1']*3}, index=['a', 'b', 'c'])
        report = price_readiness(fresh_active(source, start), target, start, end)
        self.assertEqual(report['visibly_listed_then_confirmed_sold'], 1)
        self.assertEqual(report['sale_price_at_most_5000'], 1)
        self.assertEqual(report['changed_price_between_saved_versions'], 1)


if __name__ == '__main__':
    unittest.main()
