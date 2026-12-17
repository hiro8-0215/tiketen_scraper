import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from observation_coverage import load_coverage, observed_windows


class CoverageTests(unittest.TestCase):
    def test_unicode_in_record_is_not_a_physical_newline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'observation_a.jsonl'
            p.write_text(json.dumps({'text':'a\u2028b\u2029c\u0085d'},ensure_ascii=False)+'\n',encoding='utf-8')
            self.assertEqual(len(load_coverage(Path(tmp))),1)
            p.write_text('{"text":"broken\n',encoding='utf-8')
            with self.assertRaisesRegex(json.JSONDecodeError,'physical line 1'):
                load_coverage(Path(tmp))

    def test_explicit_utc_is_normalized_not_mixed_with_local_clock(self):
        records=[dict(complete=True,event_id='e',observed_at='2026-09-27 15:00:00',
                      observed_at_utc='2026-09-27T15:00:00+00:00'),
                 dict(complete=True,event_id='e',observed_at='2026-09-27 17:00:00',
                      observed_at_utc='2026-09-27T17:00:00+00:00')]
        a=np.array(['2026-09-28T00:30:00'],dtype='datetime64[ns]')
        b=np.array(['2026-09-28T01:30:00'],dtype='datetime64[ns]')
        self.assertEqual(observed_windows(records,'e',a,b).tolist(),[True])
        records[1]['complete']=False
        self.assertEqual(observed_windows(records,'e',a,b).tolist(),[False])


if __name__=='__main__':unittest.main()
