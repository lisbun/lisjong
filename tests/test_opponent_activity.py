import unittest

from lisjong.belief.opponent_activity import Action, Event, Status, opponent_activity
from lisjong.policy_contract import Seat

A, B, *_ = Seat
T = Action.TSUMOGIRI


def observe(*actions):
    return opponent_activity(
        [Event(i, A, k) for i, k in enumerate(actions)], A, through=len(actions)
    )


class ActivityTest(unittest.TestCase):
    def test_opening(self):
        self.assertFalse(observe().all_from_start)
        self.assertEqual(observe(*[T] * 5).status, Status.PENDING)
        state = observe(*[T] * 6)
        self.assertTrue(state.all_from_start)
        self.assertTrue(state.discount_for_selection)
        self.assertEqual(
            (state.opportunities, state.tsumogiri, state.streak), (6, 6, 6)
        )
        self.assertIsNone(state.last_connection)
        self.assertEqual(state.status, Status.SUSPECTED)

    def test_recovery_and_recurrence(self):
        for action in (Action.HAND, Action.CALL, Action.REACH):
            state = observe(*[T] * 6, action)
            self.assertEqual(state.last_active, Event(6, A, action))
            self.assertFalse(state.discount_for_selection)
            self.assertFalse(state.all_from_start)
            self.assertEqual(state.streak, 0)
        for n, status in [(7, Status.ACTIVE), (8, Status.SUSPECTED)]:
            state = observe(*[T] * 6, Action.HAND, *[T] * n)
            self.assertEqual(state.status, status)
            self.assertEqual(state.tsumogiri, 6 + n)
            self.assertEqual(state.opportunities, 7 + n)

    def test_forced(self):
        state = observe(*[T] * 5, Action.REACH, T, Action.REACH_ACCEPTED, *[T] * 12)
        self.assertEqual(state.status, Status.ACTIVE)
        self.assertEqual(state.forced, 12)
        self.assertEqual(state.opportunities, 6)
        self.assertEqual(state.streak, 0)
        self.assertEqual(observe(*[Action.FORCED] * 12).status, Status.PENDING)
        self.assertEqual(
            observe(*[T] * 6, Action.REACH_ACCEPTED).status, Status.UNCERTAIN
        )

    def test_ambiguous_or_missing(self):
        for action in (Action.AMBIGUOUS, Action.GAP):
            state = observe(*[T] * 5, action, *[T] * 5)
            self.assertEqual(state.status, Status.UNCERTAIN)
            self.assertEqual(state.streak, 5)
            self.assertTrue(state.discount_for_selection)
            self.assertEqual(state.ambiguous + state.gaps, 1)
            self.assertEqual(state.opportunities, 10 + (action == Action.AMBIGUOUS))
            self.assertEqual(observe(action, Action.CALL).status, Status.ACTIVE)

    def test_connection(self):
        events = [Action.OFFLINE, *[T] * 10]
        self.assertEqual(observe(*events).status, Status.OFFLINE)
        self.assertEqual(observe(*events, Action.HAND).status, Status.ACTIVE)
        back = observe(*events, Action.ONLINE)
        self.assertEqual(back.last_connection, Event(11, A, Action.ONLINE))
        self.assertEqual(back.status, Status.ONLINE)
        self.assertEqual(back.streak, 0)
        self.assertEqual(
            observe(*events, Action.ONLINE, *[T] * 8).status, Status.SUSPECTED
        )

    def test_prefix_and_others(self):
        seq = [Event(i, A, T) for i in range(6)] + [
            Event(6, B, Action.CALL),
            Event(7, A, Action.HAND),
        ]
        self.assertEqual(
            opponent_activity(seq, A, through=6),
            opponent_activity(seq[:6], A, through=6),
        )
        self.assertEqual(opponent_activity(seq, A, through=6).status, Status.SUSPECTED)
        self.assertEqual(opponent_activity(seq, A, through=7).status, Status.ACTIVE)
        self.assertEqual(opponent_activity(seq, B, through=7).opportunities, 0)
        self.assertEqual(opponent_activity(seq, B, through=7).last_active, seq[6])

    def test_invalid(self):
        e = Event(0, A, T)
        with self.assertRaises(ValueError):
            opponent_activity([e, e], A, through=1)
        with self.assertRaises(TypeError):
            Event(0, A, "unexpected")
        with self.assertRaises(ValueError):
            opponent_activity([], A, through=True)
