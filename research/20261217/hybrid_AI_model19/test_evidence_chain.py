from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evidence_chain import FORECASTS, allowed_capture, schedule, store, verify_all, verify_files
from registration import PROTOCOL, read, sha, timestamp
from stable_inventory import feature_set


class EvidenceChainTests(unittest.TestCase):
    def test_a_capture_blocks_pre_origin_and_late_forecasts(self):
        plan=timestamp('2026-12-10T11:00:00+09:00')
        origin=plan+timedelta(minutes=10)
        freeze=plan-timedelta(days=1)
        allowed_capture(plan,origin,origin+timedelta(minutes=10),freeze)
        for when in [origin-timedelta(seconds=1),plan+timedelta(hours=2,seconds=1)]:
            with self.assertRaisesRegex(ValueError,'secured'):
                allowed_capture(plan,origin,when,freeze)

    def test_slot_safety_and_no_optional_origins(self):
        lock=timestamp('2026-12-03T09:00+09:00')
        p=read(PROTOCOL)
        origin=lock+timedelta(days=1)
        keys=[(origin+i*timedelta(days=7,hours=2)).isoformat() for i in range(5)]
        self.assertEqual(len(schedule(lock,keys,p)),5)
        with self.assertRaisesRegex(ValueError,'exactly'):
            schedule(lock,keys+[(origin+timedelta(days=40)).isoformat()],p)
        with self.assertRaisesRegex(ValueError,'allowance'):
            schedule(lock,[(origin+i*timedelta(days=7)).isoformat() for i in range(5)],p)

    def test_receipts_cannot_be_replaced_and_hash_detects_edit(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'signed.json'
            store(p,{'model':'candidate'})
            check={str(p):sha(p)}
            with self.assertRaises(FileExistsError):
                store(p,{'model':'different'})
            verify_files(check)
            p.write_text('{}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'frozen bytes'):
                verify_files(check)

    def test_observation_age_removed_without_removing_asof_quote(self):
        cols=['price','days_since_listing','market_new_3d','market_active_count',
              'market_sell_through_3d','market_deleted_7d','market_sold_1d']
        self.assertEqual(feature_set(cols,[],'snapshot_only')[0],['price','market_active_count'])
        self.assertEqual(feature_set(cols,[],'no_discovery')[0],cols[:1]+cols[3:])

    def test_verify_requires_every_forecast_in_the_receipt(self):
        start=timestamp('2026-12-10T12:00:00+09:00')
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            frozen=root/'freeze.json'
            candidate={'roles':{},'origins':[start.isoformat()],
                       'registered_at':(start-timedelta(days=1)).isoformat()}
            store(frozen,candidate)
            proof=root/'snapshot_evidence.json'
            store(proof,{'at':start.isoformat()})
            forecasts={}
            for name in FORECASTS:
                path=root/name
                path.write_bytes(name.encode())
                forecasts[name]=sha(path)
            manifest=root/'manifest.json'
            store(manifest,{'scope':'source_only_inference','outcome_paths':[],
                  'observed_origin_jst':start.isoformat(),'freeze_sha256':sha(frozen),
                  'slot':1,'source_evidence_sha256':sha(proof),'forecast_sha256':forecasts})
            receipt={'type':'sealed_origin_v1','slot':1,'freeze_sha256':sha(frozen),
                     'observed_origin_jst':start.isoformat(),'sealed_at':start.isoformat(),
                     'earliest_score_at':(start+timedelta(days=7)).isoformat(),
                     'evidence':str(proof),'evidence_sha256':sha(proof),
                     'forecast_manifest':str(manifest),'forecast_manifest_sha256':sha(manifest),
                     'forecast_files':{str(root/k):h for k,h in forecasts.items()}}
            ok,bad=root/'complete.json',root/'incomplete.json'
            store(ok,receipt)
            store(bad,dict(receipt,forecast_files={k:v for k,v in receipt['forecast_files'].items()
                                                if not k.endswith('demand.joblib')}))
            with patch('evidence_chain.open_freeze',return_value=candidate):
                at=start+timedelta(days=7)
                self.assertFalse(verify_all(frozen,[ok],now=at)['performance_verified'])
                with self.assertRaisesRegex(ValueError,'bind all forecast files'):
                    verify_all(frozen,[bad],now=at)
