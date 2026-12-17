import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from remote_development_labels import CHANGES, archived_evidence, arrivals, names_for, pinned_endpoint, window


START=pd.Timestamp('2026-11-20 12:00:00')


class RemoteLabelsTest(unittest.TestCase):
    def test_isolated_git_changes_only_tree_lookup_not_blob_validation(self):
        commit='a'*40
        entries={'file':'b'*40}
        clone=Path('isolated')
        with patch('remote_development_labels.tree_entries',return_value=entries) as local_tree, \
                patch('remote_development_labels.api_tree_entries',return_value=entries) as rest_tree, \
                patch('remote_development_labels.remote_reader',return_value=object()) as verified_reader:
            self.assertEqual(pinned_endpoint(commit,clone),pinned_endpoint(commit))
            local_tree.assert_called_once_with(clone,commit)
            rest_tree.assert_called_once_with(commit)
            self.assertEqual([call.args for call in verified_reader.call_args_list],[(commit,entries)]*2)

    def test_requires_observed_full_window_not_just_date(self):
        initial=pd.DataFrame({'last_observed_at':[START]})
        def target(hours):
            return pd.DataFrame({'last_observed_at':[START+pd.Timedelta(hours=hours)]})
        self.assertEqual(window(initial,target(168))[0],START)
        self.assertEqual(window(initial,target(170))[1],START+pd.Timedelta(hours=170))
        for hour in (167,171):
            with self.assertRaisesRegex(ValueError,'mature'):
                window(initial,target(hour))

    def test_change_groups_must_cover_each_utc_day_and_not_repeat_legacy_prefix(self):
        value={'newly_observed_id':True,'ticket_id':'x',
               'observed_at_utc':'2026-11-20T03:15:00+00:00','after':{'price':15000},'first_api_quote':{}}
        data=(json.dumps(value)+'\n').encode()
        names={'ticket_changes_20261120.jsonl':data,'ticket_changes_20261120_001.jsonl':data}
        self.assertEqual(len(list(arrivals(names,names.__getitem__))),1)
        self.assertEqual(list(arrivals(names,names.__getitem__))[0]['first_api_quote'],{})
        with self.assertRaisesRegex(ValueError,'Missing dated'):
            names_for(names,CHANGES,START,START+pd.Timedelta(days=1))
        names['ticket_changes_20261120_001.jsonl']=b'conflict'
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            list(arrivals(names,names.__getitem__))

    def test_archive_ledger_hash_mismatch_stops_before_remote_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)
            (target/'arrival_evidence.jsonl').write_bytes(b'different')
            with self.assertRaisesRegex(ValueError,'changed'):
                archived_evidence(target,{'evidence_hashes':{'arrival_evidence.jsonl':'wrong'}},{},
                                  lambda name:self.fail('Unexpected remote read'))
