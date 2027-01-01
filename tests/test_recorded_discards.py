"""牌譜の打牌ごとの、予測の入力と正解用の完全情報のtest。手作りの牌譜だけを使う。"""

import unittest

from record_fixtures import (
    all_action_families_game,
    ankan,
    chi,
    dahai,
    daiminkan,
    dora,
    pon,
    reach,
    reach_accepted,
    start_kyoku,
    tsumo,
)

from lisjong.belief.ron_legal_ground_truth import MissedRonState
from lisjong.deal_in.rules import opening_hand_unchanged, remaining_draws
from lisjong.deal_in.truth import deal_in_truth
from lisjong.hand_evaluation.scoring import RiichiStatus
from lisjong.policy_contract import MeldKind, Seat
from lisjong.records.discards import recorded_discards
from lisjong.records.mjai_events import MjaiReplayError, UnsupportedReason
from lisjong.records.mjai_tiles import tile_from_mjai


def hand(text: str) -> list[str]:
    return text.split()


# 席1は2s・5s待ちの平和（断么九なし）。他の3人は鳴きや和了に関わらない手。
WAITING = hand("1m 2m 3m 4m 5m 6m 7p 8p 9p 3s 4s 9s 9s")
FILLER = hand("1p 1p 2p 4p 6p 7m 9m 1s 6s E S W N")
OTHER = hand("1m 4m 8m 8m 3p 5p 8p 7s 8s E P F C")
THIRD = hand("2m 5m 9m 2p 6p 9p 1s 6s S W N P F")
HANDS = [FILLER, WAITING, OTHER, THIRD]


def turn(actor: int, pai: str) -> list[dict]:
    return [tsumo(actor, pai), dahai(actor, pai, tsumogiri=True)]


def last(events) -> object:
    return list(recorded_discards(events))[-1]


def context(recorded, opponent: Seat):
    return next(
        state.context for state in recorded.full_states if state.opponent == opponent
    )


class MissedRonTests(unittest.TestCase):
    """平和のロンを見逃した席1の振聴。"""

    def test_temporary_furiten_lasts_until_the_own_draw(self) -> None:
        events = [start_kyoku(hands=HANDS), *turn(0, "5s"), *turn(1, "C")]
        before = last(events[:3])
        self.assertIs(
            context(before, Seat.SEAT_1).missed_ron_state, MissedRonState.NONE
        )
        # 席0が5sを切った後、席1がツモるまでの間に鳴きで席2の打牌が入る。
        called = [
            start_kyoku(hands=[FILLER, WAITING, hand("5s 5s") + OTHER[2:], THIRD]),
            *turn(0, "5sr"),
            pon(2, 0, "5sr", ["5s", "5s"]),
            dahai(2, "C"),
            *turn(3, "C"),
            *turn(0, "E"),
            *turn(1, "C"),
            *turn(2, "9s"),
        ]
        states = [
            context(recorded, Seat.SEAT_1).missed_ron_state
            for recorded in recorded_discards(called)
            if recorded.policy_input.self_seat != Seat.SEAT_1
        ]
        temporary, none = MissedRonState.TEMPORARY, MissedRonState.NONE
        self.assertEqual(states, [none, temporary, temporary, temporary, none])

    def test_riichi_furiten_is_permanent_and_makes_every_tile_safe(self) -> None:
        events = [
            start_kyoku(hands=HANDS),
            *turn(0, "E"),
            tsumo(1, "C"),
            reach(1),
            dahai(1, "C", tsumogiri=True),
            reach_accepted(1),
            *turn(2, "5s"),
            *turn(3, "N"),
            *turn(0, "W"),
            *turn(1, "P"),
            *turn(2, "W"),
        ]
        records = list(recorded_discards(events))
        open_wait = next(s for s in records[2].full_states if s.opponent == Seat.SEAT_1)
        self.assertTrue(any(row.shape for row in deal_in_truth(open_wait).rows))
        for recorded in (records[3], records[4], records[6]):
            state = next(s for s in recorded.full_states if s.opponent == Seat.SEAT_1)
            self.assertIs(state.context.missed_ron_state, MissedRonState.RIICHI)
            truth = deal_in_truth(state)
            self.assertTrue(truth.tenpai and truth.furiten)
            self.assertFalse(any(row.shape for row in truth.rows))


class RiichiTests(unittest.TestCase):
    DECLARATION = [
        tsumo(1, "C"),
        reach(1),
        dahai(1, "C", tsumogiri=True),
        reach_accepted(1),
    ]

    def test_ippatsu_ends_at_the_own_next_discard(self) -> None:
        events = [
            start_kyoku(hands=HANDS),
            *turn(0, "E"),
            *self.DECLARATION,
            *turn(2, "W"),
            *turn(3, "N"),
            *turn(0, "N"),
            *turn(1, "P"),
            *turn(2, "P"),
        ]
        records = list(recorded_discards(events))
        flags = [
            context(recorded, Seat.SEAT_1).is_ippatsu
            for recorded in (records[2], records[3], records[4], records[6])
        ]
        self.assertEqual(flags, [True, True, True, False])

    def test_ippatsu_ends_at_a_call(self) -> None:
        events = [
            start_kyoku(hands=HANDS),
            *turn(0, "E"),
            *self.DECLARATION,
            *turn(2, "W"),
            *turn(3, "5p"),
            chi(0, 3, "5p", ["4p", "6p"]),
            dahai(0, "N"),
        ]
        self.assertFalse(context(last(events), Seat.SEAT_1).is_ippatsu)

    def test_called_declaration_tile_gives_no_ippatsu(self) -> None:
        declaration = self.DECLARATION[:3]
        call = pon(3, 1, "C", ["C", "C"])
        hands = [FILLER, WAITING, OTHER[:-1] + ["N"], hand("C C") + THIRD[2:]]
        for order in (
            [*declaration, reach_accepted(1), call],
            [*declaration, call, reach_accepted(1)],
        ):
            events = [start_kyoku(hands=hands), *turn(0, "E"), *order, dahai(3, "S")]
            found = context(last(events), Seat.SEAT_1)
            self.assertIs(found.riichi_status, RiichiStatus.DOUBLE_RIICHI)
            self.assertFalse(found.is_ippatsu)

    def test_double_riichi_needs_an_uninterrupted_first_turn(self) -> None:
        first = [start_kyoku(hands=HANDS), *turn(0, "E"), *self.DECLARATION]
        later = [
            start_kyoku(hands=HANDS),
            *turn(0, "E"),
            *turn(1, "N"),
            *turn(2, "W"),
            *turn(3, "N"),
            *turn(0, "W"),
            *self.DECLARATION,
        ]
        after_call = [
            start_kyoku(hands=[FILLER, WAITING, hand("E") + OTHER[1:], THIRD]),
            *turn(0, "E"),
            pon(2, 0, "E", ["E", "E"]),
            dahai(2, "C"),
            *turn(3, "N"),
            *turn(0, "W"),
            *self.DECLARATION,
        ]
        for events, expected in (
            (first, RiichiStatus.DOUBLE_RIICHI),
            (later, RiichiStatus.RIICHI),
            (after_call, RiichiStatus.RIICHI),
        ):
            recorded = last([*events, *turn(2, "P")])
            self.assertIs(context(recorded, Seat.SEAT_1).riichi_status, expected)

    def test_stick_payment_and_declaration_tile_are_public(self) -> None:
        events = [
            start_kyoku(hands=HANDS, kyotaku=1),
            *turn(0, "E"),
            *self.DECLARATION,
            *turn(2, "W"),
        ]
        records = list(recorded_discards(events))
        # 宣言牌を切る判断の時点では、まだ供託を払っていない。
        declaring = records[1].policy_input
        self.assertEqual(declaring.round.riichi_sticks, 1)
        self.assertEqual(declaring.players[1].score, 25000)
        after = records[2].policy_input
        self.assertEqual(after.round.riichi_sticks, 2)
        self.assertEqual(after.players[1].score, 24000)
        self.assertEqual(after.players[1].riichi_declaration_discard_order, 1)


class LastDiscardTests(unittest.TestCase):
    def test_only_the_discard_after_the_70th_draw_is_last(self) -> None:
        # 枚数だけを確かめるため、物理的にはあり得ない同じ牌のツモ切りを続ける。
        events = [start_kyoku(hands=HANDS)]
        for index in range(70):
            events.extend(turn(index % 4, "P"))
        records = list(recorded_discards(events))
        flags = [recorded.full_states[0].is_last_discard for recorded in records]
        self.assertEqual(flags, [False] * 69 + [True])
        self.assertEqual(records[0].policy_input.round.live_wall_tiles_remaining, 69)
        self.assertEqual(records[-1].policy_input.round.live_wall_tiles_remaining, 0)
        with self.assertRaises(MjaiReplayError):
            list(recorded_discards([*events, *turn(2, "P")]))


class RemainingDrawsTests(unittest.TestCase):
    def test_public_count_matches_the_recorded_draws(self) -> None:
        # チー・ポン・大明槓・暗槓・加槓をすべて含む。
        records = list(recorded_discards(all_action_families_game()))
        kinds = {
            meld.kind
            for recorded in records
            for player in recorded.policy_input.players
            for meld in player.melds
        }
        self.assertEqual(kinds, set(MeldKind))
        for recorded in records:
            public = recorded.policy_input
            self.assertEqual(
                remaining_draws(public), public.round.live_wall_tiles_remaining
            )


class RiichiLabRuleTests(unittest.TestCase):
    """記録元のRiichiLabに合わせた規則（標準ルールと違う点を含む）。"""

    def test_yakuless_missed_tile_also_gives_temporary_furiten(self) -> None:
        # 席1は9sをポンし、2m（役なし）と白の双ポンで待つ。
        waiting = hand("2m 2m P P 9s 9s 4p 5p 6p 7p 8p 9p 1s")
        others = [
            hand("1p 1p 2p 4p 6p 7m 9m 1s 6s E S W N"),
            waiting,
            hand("1m 4m 8m 8m 3p 5p 8p 7s 8s E F F C"),
            hand("5m 5m 9m 2p 6p 9p 1s 6s S W N F C"),
        ]
        events = [
            start_kyoku(hands=others),
            *turn(0, "9s"),
            pon(1, 0, "9s", ["9s", "9s"]),
            dahai(1, "1s"),
            *turn(2, "2m"),
            *turn(3, "E"),
            *turn(0, "S"),
            *turn(1, "C"),
            *turn(2, "W"),
        ]
        records = list(recorded_discards(events))
        white = tile_from_mjai("P").tile_type
        found = []
        for recorded in (records[2], records[3], records[4], records[6]):
            state = next(s for s in recorded.full_states if s.opponent == Seat.SEAT_1)
            truth = deal_in_truth(state)
            found.append(
                any(
                    r.shape is not None and r.tile.tile_type == white
                    for r in truth.rows
                )
            )
        self.assertEqual(found, [True, False, False, True])

    def test_last_discard_after_a_rinshan_draw_is_last(self) -> None:
        events = [start_kyoku(hands=[FILLER, hand("C C C") + WAITING[3:], *HANDS[2:]])]
        # 枚数だけを確かめるため、同じ牌のツモ切りで残り1枚まで進める。
        for index in range(68):
            events.extend(turn(index % 4, "P"))
        events += [tsumo(0, "C"), dahai(0, "C", tsumogiri=True)]
        events += [
            daiminkan(1, 0, "C", ["C", "C", "C"]),
            tsumo(1, "N"),
            dahai(1, "N", tsumogiri=True),
        ]
        recorded = last(events)
        self.assertEqual(recorded.policy_input.round.live_wall_tiles_remaining, 0)
        self.assertTrue(all(state.is_last_discard for state in recorded.full_states))

    def test_kan_dora_revealed_after_the_choice_is_only_in_the_truth(self) -> None:
        hands = [FILLER, hand("C C C") + WAITING[3:], *HANDS[2:]]
        events = [
            start_kyoku(hands=hands),
            *turn(0, "C"),
            daiminkan(1, 0, "C", ["C", "C", "C"]),
            tsumo(1, "N"),
            dora("3p"),
            dahai(1, "N", tsumogiri=True),
            *turn(2, "W"),
        ]
        _, kan_discard, following = recorded_discards(events)
        new = tile_from_mjai("3p")
        self.assertNotIn(new, kan_discard.policy_input.round.dora_indicators)
        for state in kan_discard.full_states:
            self.assertEqual(state.dora_indicators[-1], new)
        self.assertEqual(following.policy_input.round.dora_indicators[-1], new)

    def test_ankan_dora_revealed_before_the_draw_is_visible(self) -> None:
        hands = [hand("1p 1p 1p") + FILLER[3:], *HANDS[1:]]
        events = [
            start_kyoku(hands=hands),
            tsumo(0, "1p"),
            ankan(0, ["1p", "1p", "1p", "1p"]),
            dora("3p"),
            tsumo(0, "N"),
            dahai(0, "N", tsumogiri=True),
        ]
        dora_tiles = last(events).policy_input.round.dora_indicators
        self.assertEqual(dora_tiles[-1], tile_from_mjai("3p"))


class InformationBoundaryTests(unittest.TestCase):
    def test_opponent_hands_never_change_the_prediction_input(self) -> None:
        def records(hands):
            events = [
                start_kyoku(hands=hands),
                *turn(0, "5s"),
                *turn(1, "C"),
                *turn(2, "2s"),
                tsumo(0, "W"),
                dahai(0, "W", tsumogiri=True),
            ]
            return [
                recorded
                for recorded in recorded_discards(events)
                if recorded.policy_input.self_seat == Seat.SEAT_0
            ]

        baseline = records(HANDS)
        changed = records([FILLER, THIRD, WAITING, OTHER])
        for left, right in zip(baseline, changed, strict=True):
            self.assertEqual(left.policy_input, right.policy_input)
            self.assertEqual(left.activities, right.activities)
            self.assertNotEqual(left.full_states, right.full_states)

    def test_the_recorded_discard_is_not_in_its_own_input(self) -> None:
        recorded = next(recorded_discards([start_kyoku(hands=HANDS), *turn(0, "5sr")]))
        self.assertEqual(recorded.tile, tile_from_mjai("5sr"))
        self.assertTrue(recorded.tsumogiri)
        self.assertEqual(recorded.policy_input.players[0].discards, ())
        self.assertEqual(len(recorded.policy_input.own_hand.concealed_tiles), 14)

    def test_later_events_do_not_change_earlier_discards(self) -> None:
        events = all_action_families_game()
        whole = list(recorded_discards(events))
        cut = whole[5].event_index + 1
        self.assertEqual(list(recorded_discards(events[:cut])), whole[:6])

    def test_activity_agrees_with_the_public_river(self) -> None:
        unchanged = 0
        for recorded in recorded_discards(all_action_families_game()):
            for state, activity in zip(
                recorded.full_states, recorded.activities, strict=True
            ):
                # 集計と公開状態が食い違えばValueErrorになる。
                unchanged += opening_hand_unchanged(
                    recorded.policy_input, state.opponent, activity
                )
        self.assertGreater(unchanged, 0)


class BrokenRecordTests(unittest.TestCase):
    def test_missing_scores_or_sticks_stop(self) -> None:
        for field in ("scores", "kyotaku"):
            start = start_kyoku(hands=HANDS)
            del start[field]
            with self.subTest(field), self.assertRaises(MjaiReplayError) as caught:
                list(recorded_discards([start, *turn(0, "E")]))
            self.assertIs(
                caught.exception.reason, UnsupportedReason.MISSING_REQUIRED_FIELD
            )

    def test_events_outside_a_round_stop(self) -> None:
        with self.assertRaises(MjaiReplayError):
            list(recorded_discards(turn(0, "E")))


if __name__ == "__main__":
    unittest.main()
