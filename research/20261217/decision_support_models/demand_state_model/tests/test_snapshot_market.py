import sys
import unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import add_market_features, snapshot_market_tickets


class SnapshotMarketTests(unittest.TestCase):
    def test_acquisition_clock_skew_does_not_empty_inventory(self):
        moment = pd.Timestamp('2026-09-27 23:22:43')
        tickets = pd.DataFrame(dict(ticket_id=['a','b','stale','unknown','future'],
            event_id=['e']*5, status=['listing']*5, price=[10000,12000,1,2,3],
            observation_state=['active','active','active','absent_unverified','active'],
            first_observed_at=[moment-pd.Timedelta(days=1)]*5,
            last_observed_at=[moment-pd.Timedelta(minutes=20), moment-pd.Timedelta(minutes=21),
                moment-pd.Timedelta(hours=3), moment-pd.Timedelta(minutes=1), moment+pd.Timedelta(minutes=1)],
            sold_at=[pd.NaT]*5, performance_at=[moment+pd.Timedelta(days=30)]*5))
        before = tickets.copy(deep=True)
        landmarks = tickets.iloc[:2].assign(landmark_at=moment)
        old = add_market_features(landmarks,tickets)
        fixed = add_market_features(landmarks,tickets,snapshot_as_of=moment)
        self.assertEqual(old.market_active_count.tolist(), [1,1]) # future poll must not enter fixed view
        self.assertEqual(fixed.market_active_count.tolist(), [2,2])
        self.assertEqual(fixed.market_price_median.tolist(), [11000.,11000.])
        pd.testing.assert_frame_equal(before,tickets)
        self.assertEqual(set(snapshot_market_tickets(tickets,moment).ticket_id), {'a','b'})
        with self.assertRaisesRegex(ValueError,'historical'):
            add_market_features(landmarks.assign(landmark_at=moment-pd.Timedelta(days=1)),tickets,snapshot_as_of=moment)

    def test_bounded_window_does_not_fabricate_training_confirmation(self):
        moment=pd.Timestamp('2026-09-27 23:00')
        tickets=pd.DataFrame(dict(ticket_id=['x'],event_id=['e'],status=['listing'],price=[10000],
            observation_state=['active'],first_observed_at=[moment-pd.Timedelta(days=1)],
            last_observed_at=[moment-pd.Timedelta(hours=2)],sold_at=[pd.NaT]))
        self.assertEqual(len(snapshot_market_tickets(tickets,moment)),1)
        self.assertEqual(len(snapshot_market_tickets(tickets,moment+pd.Timedelta(seconds=1))),0)


if __name__=='__main__': unittest.main()
