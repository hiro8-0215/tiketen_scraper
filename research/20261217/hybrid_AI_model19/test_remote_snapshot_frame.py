import gzip
import hashlib
import json
import unittest

from remote_snapshot_frame import assemble


def sample(cutoff='2026-09-24T06:00:00+00:00'):
    master=b'ticket_id,event_id,last_observed_at\na,event,2026-09-25 01:00:00\nb,event,2026-09-23 01:00:00\n'
    return {'a_master.csv':master,'a_master.csv.gz':gzip.compress(master),
            'observation_20260924.jsonl':json.dumps({'observed_at_timezone':'UTC',
                                                                'observed_at_utc':cutoff}).encode()}


class RemoteFrameTest(unittest.TestCase):
    def test_preserves_plain_hash_and_switches_only_proven_utc_rows(self):
        blobs=sample()
        frame,receipt=assemble(blobs,blobs.__getitem__)
        self.assertEqual(receipt['csv_hashes'],{'a_master.csv':hashlib.sha256(blobs['a_master.csv']).hexdigest()})
        self.assertEqual(frame.last_observed_at.astype(str).tolist(),[
            '2026-09-25 10:00:00','2026-09-23 01:00:00'])

    def test_refuses_conflicting_formats_and_invalid_clocks(self):
        blobs=sample()
        blobs['a_master.csv.gz']=gzip.compress(b'different')
        with self.assertRaisesRegex(ValueError,'conflicting'):
            assemble(blobs,blobs.__getitem__)
        blobs=sample('2026-09-24T06:00:00+09:00')
        with self.assertRaisesRegex(ValueError,'UTC offset'):
            assemble(blobs,blobs.__getitem__)
