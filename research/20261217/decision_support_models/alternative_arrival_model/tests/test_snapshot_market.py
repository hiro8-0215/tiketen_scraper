import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import add_market_features, snapshot_market_tickets


class SnapshotMarketTests(unittest.TestCase):
    def test_recent_active_inventory_is_not_empty_or_uncertain_inventory(self):
        moment=pd.Timestamp('2026-09-27 23:22:43')
        tickets=pd.DataFrame(dict(ticket_id=['a','b','stale','paused','future'], event_id=['e']*5,
            status=['listing']*5, observation_state=['active','active','active','paused','active'],
            price=[10000,12000,1,2,3],first_observed_at=[moment-pd.Timedelta(days=1)]*5,
            last_observed_at=[moment-pd.Timedelta(minutes=20),moment-pd.Timedelta(minutes=21),
                moment-pd.Timedelta(hours=3),moment-pd.Timedelta(minutes=1),moment+pd.Timedelta(minutes=1)],
            sold_at=[pd.NaT]*5))
        before=tickets.copy(deep=True)
        frame=tickets.iloc[:2].assign(landmark_at=moment)
        fixed=add_market_features(frame,tickets,snapshot_as_of=moment)
        self.assertEqual(fixed.market_active_count.tolist(),[2,2])
        self.assertEqual(fixed.market_price_median.tolist(),[11000.,11000.])
        pd.testing.assert_frame_equal(tickets,before)
        self.assertEqual(set(snapshot_market_tickets(tickets,moment).ticket_id),{'a','b'})
        with self.assertRaisesRegex(ValueError,'historical'):
            add_market_features(frame.assign(landmark_at=moment-pd.Timedelta(days=1)),tickets,snapshot_as_of=moment)


if __name__=='__main__': unittest.main()
