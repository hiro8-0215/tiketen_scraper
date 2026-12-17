from unittest import TestCase

import pandas as pd

from verify_prospective_buy import HORIZONS, match_actions, score_actions


class VerifyProspectiveBuyTests(TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'origin': 'heldout_november', 'event_id': 'evt',
                                   'landmark_at': pd.Timestamp('2026-11-20 12:07:44'),
                                   'ticket_id': 'evt|ticket:1', 'horizon_days': HORIZONS,
                                   'profile': 'balanced', 'policy': 'direct_buy', 'action': 'buy_now'})

    def test_replay_normalizes_selected_direct_only(self):
        direct = pd.concat([self.frame.assign(method='selected'),
                            self.frame.assign(method='unfiltered_half_diagnostic', action='wait')])
        policies = self.frame.assign(recipe='always_wait', action='wait').drop(columns='policy')
        replay = score_actions(policies, direct)
        expected = pd.concat([self.frame, self.frame.assign(policy='always_wait', action='wait')])
        self.assertEqual(match_actions(expected, replay, {})['rows'], 2 * len(HORIZONS))

    def test_change_or_drop_is_not_silently_ignored(self):
        differing = self.frame.copy()
        differing.loc[0, 'action'] = 'wait'
        with self.assertRaises(AssertionError):
            match_actions(self.frame, differing, {})
        with self.assertRaises(ValueError):
            match_actions(self.frame, self.frame.iloc[1:], {})

    def test_known_alias_resolves_a_raw_source_ticket(self):
        old = self.frame.assign(ticket_id='old')
        self.assertEqual(match_actions(old, self.frame, {'evt|ticket:old': 'evt|ticket:1'})['rows'],
                         len(HORIZONS))
