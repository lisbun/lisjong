"""牌譜の読み取りと、本人から見える状態の復元のtest。手作りの牌譜だけを使う。"""

import copy
import dataclasses
import subprocess
import sys
import unittest

from record_fixtures import (
    DEFAULT_HANDS,
    all_action_families_game,
    chi,
    dahai,
    hora,
    ryukyoku,
    simple_game,
    start_kyoku,
    tsumo,
)

from lisjong.policy_contract import MeldKind, RiichiState, Seat, Tile
from lisjong.policy_contract.tile import TileCategory, TileType
from lisjong.records.mjai_events import (
    MjaiReplayError,
    UnsupportedReason,
    VisibleEventKind,
    project_visible_event,
    scrub_hidden_fields,
)
from lisjong.records.mjai_tiles import tile_from_mjai
from lisjong.records.player_safe import DecisionKind, PlayerSafeRoundState

SEATS = tuple(Seat)


def restore(events, viewer: Seat) -> PlayerSafeRoundState:
    state = PlayerSafeRoundState(viewer)
    for event in events:
        state.apply(project_visible_event(event, viewer))
    return state


def until(events, kind: str, *, after: bool = False):
    index = next(i for i, event in enumerate(events) if event["type"] == kind)
    return events[: index + after]


class TileNotationTests(unittest.TestCase):
    def test_all_37_tiles(self) -> None:
        for suit, category in zip(
            "mps",
            (TileCategory.MANZU, TileCategory.PINZU, TileCategory.SOUZU),
            strict=True,
        ):
            for rank in range(1, 10):
                expected = Tile(TileType(category, rank))
                self.assertEqual(tile_from_mjai(f"{rank}{suit}"), expected)
            red = Tile(TileType(category, 5), is_red=True)
            self.assertEqual(tile_from_mjai(f"5{suit}r"), red)
        for rank, letter in enumerate("ESWNPFC", start=1):
            expected = Tile(TileType(TileCategory.HONOR, rank))
            self.assertEqual(tile_from_mjai(letter), expected)

    def test_unsupported_notation_is_rejected(self) -> None:
        for value in ("?", "0m", "1mr", "10m", "1z", "", "r"):
            with self.subTest(value), self.assertRaises(ValueError):
                tile_from_mjai(value)
        with self.assertRaises(TypeError):
            tile_from_mjai(5)


class VisibilityTests(unittest.TestCase):
    def test_hidden_fields_never_change_the_projection(self) -> None:
        for event in all_action_families_game():
            for viewer in SEATS:
                self.assertEqual(
                    project_visible_event(event, viewer),
                    project_visible_event(scrub_hidden_fields(event, viewer), viewer),
                )

    def test_opponent_draw_and_terminal_payload_are_not_projected(self) -> None:
        visible = project_visible_event(tsumo(0, "5mr"), Seat.SEAT_2)
        self.assertIs(visible.kind, VisibleEventKind.OPPONENT_DRAW)
        self.assertIsNone(visible.tile)
        for event in (hora(0, 1, "1m", ura=["9s"]), ryukyoku(tenpai_hands=[["1m"]])):
            visible = project_visible_event(event, Seat.SEAT_3)
            self.assertIs(visible.kind, VisibleEventKind.ROUND_TERMINAL)
            self.assertIsNone(visible.tile)
            self.assertEqual(visible.tiles, ())

    def test_opponent_hands_do_not_change_the_snapshot(self) -> None:
        first, second, third, fourth = DEFAULT_HANDS
        body = [tsumo(0, "5mr")]

        def snapshot(hands):
            events = [start_kyoku(hands=hands), *body]
            return restore(events, Seat.SEAT_0).snapshot(DecisionKind.TURN)

        self.assertEqual(
            snapshot(DEFAULT_HANDS), snapshot([first, third, fourth, second])
        )
        self.assertNotEqual(
            snapshot(DEFAULT_HANDS), snapshot([second, first, third, fourth])
        )

    def test_later_events_do_not_change_an_earlier_snapshot(self) -> None:
        events = all_action_families_game()
        state = restore(until(events, "reach", after=True), Seat.SEAT_2)
        before = state.snapshot(DecisionKind.RIICHI_DISCARD)
        kept = copy.deepcopy(before)
        for event in events[len(until(events, "reach", after=True)) :]:
            state.apply(project_visible_event(event, Seat.SEAT_2))
        self.assertEqual(before, kept)

    def test_snapshot_fields_declare_the_information_boundary(self) -> None:
        snapshot = restore(until(simple_game(), "dahai"), Seat.SEAT_0).snapshot(
            DecisionKind.TURN
        )
        self.assertEqual(
            {field.name for field in dataclasses.fields(snapshot)},
            {
                "viewer_seat",
                "decision_kind",
                "prevailing_wind",
                "hand_number",
                "honba",
                "dealer_seat",
                "round_start_seat_scores",
                "own_concealed_tiles",
                "own_drawn_tile",
                "public",
                "visible_event_index",
            },
        )

    def test_reader_loads_no_truth_learning_or_simulator(self) -> None:
        code = (
            "import sys, lisjong.records.player_safe\n"
            "bad = [name for name in sys.modules if name.split('.')[0] in "
            "('riichienv', 'torch') or name.startswith(('lisjong.learning', "
            "'lisjong.deal_in', 'lisjong.belief', 'lisjong.policies'))]\n"
            "assert not bad, bad\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


class RoundStateTests(unittest.TestCase):
    def test_all_seats_agree_on_the_public_state(self) -> None:
        states = [PlayerSafeRoundState(seat) for seat in SEATS]
        for event in all_action_families_game():
            for state in states:
                state.apply(project_visible_event(event, state.viewer_seat))
            views = [state.public_view() for state in states]
            self.assertEqual(views, [views[0]] * 4)

    def test_first_round_of_every_action_family(self) -> None:
        events = until(all_action_families_game(), "hora")
        states = [restore(events, seat) for seat in SEATS]
        view = states[0].public_view()
        self.assertEqual(
            [[meld.kind for meld in melds] for melds in view.melds],
            [
                [],
                [MeldKind.KAKAN, MeldKind.CHI],
                [],
                [MeldKind.PON, MeldKind.ANKAN, MeldKind.DAIMINKAN],
            ],
        )
        self.assertEqual(
            view.riichi_states,
            (
                RiichiState.NONE,
                RiichiState.NONE,
                RiichiState.ACCEPTED,
                RiichiState.NONE,
            ),
        )
        self.assertEqual(len(view.dora_indicators), 4)
        self.assertEqual(view.accepted_riichi_declarations, 1)
        self.assertEqual(
            [discard.called_by for discard in view.discards[0]],
            [Seat.SEAT_1, Seat.SEAT_1, Seat.SEAT_3],
        )
        orders = sorted(
            discard.order for discards in view.discards for discard in discards
        )
        self.assertEqual(orders, list(range(len(orders))))
        self.assertEqual([state.structural_hand_size() for state in states], [13] * 4)

    def test_red_five_and_drawn_tile_are_kept(self) -> None:
        snapshot = restore(until(simple_game(), "dahai"), Seat.SEAT_0).snapshot(
            DecisionKind.TURN
        )
        red = tile_from_mjai("5mr")
        self.assertEqual(snapshot.own_drawn_tile, red)
        self.assertIn(red, snapshot.own_concealed_tiles)
        self.assertEqual(len(snapshot.own_concealed_tiles), 14)

    def test_scores_stay_at_the_round_start_value(self) -> None:
        events = until(all_action_families_game(), "hora")
        snapshot = restore(events, Seat.SEAT_0).snapshot(DecisionKind.CALL_RESPONSE)
        self.assertEqual(snapshot.round_start_seat_scores, (25000,) * 4)
        self.assertEqual(snapshot.public.round_start_riichi_sticks, 0)

    def test_new_round_starts_from_an_empty_state(self) -> None:
        events = all_action_families_game()
        second = max(i for i, e in enumerate(events) if e["type"] == "start_kyoku")
        whole = restore(events[: second + 1], Seat.SEAT_0)
        alone = restore([events[second]], Seat.SEAT_0)
        self.assertEqual(whole.public_view(), alone.public_view())
        self.assertEqual(whole.own_concealed_tiles, alone.own_concealed_tiles)


class BrokenRecordTests(unittest.TestCase):
    def assert_stops(self, events, reason: UnsupportedReason, seat=Seat.SEAT_0) -> None:
        with self.assertRaises(MjaiReplayError) as caught:
            restore(events, seat)
        self.assertIs(caught.exception.reason, reason)

    def test_broken_records_stop_with_a_reason(self) -> None:
        start = start_kyoku()
        short = start_kyoku(hands=[DEFAULT_HANDS[0][:-1], *DEFAULT_HANDS[1:]])
        cases = {
            "未知の種類": (
                [start, {"type": "unknown"}],
                UnsupportedReason.UNRECOGNIZED_EVENT_TYPE,
            ),
            "未知の牌": (
                [start, tsumo(0, "0m")],
                UnsupportedReason.UNRECOGNIZED_TILE_NOTATION,
            ),
            "項目の欠落": (
                [start, tsumo(0, "1p"), {"type": "dahai", "actor": 0, "pai": "1p"}],
                UnsupportedReason.MISSING_REQUIRED_FIELD,
            ),
            "局の外": ([tsumo(0, "1p")], UnsupportedReason.EVENT_OUT_OF_ORDER),
            "配牌の不足": ([short], UnsupportedReason.INCOMPLETE_INITIAL_HANDS),
            "持っていない牌": (
                [start, tsumo(0, "1p"), dahai(0, "9p")],
                UnsupportedReason.HAND_ACCOUNTING_VIOLATION,
            ),
            "鳴いた牌の不一致": (
                [
                    start,
                    tsumo(0, "4p"),
                    dahai(0, "4p", tsumogiri=True),
                    chi(1, 0, "7p", ["8p", "9p"]),
                ],
                UnsupportedReason.AMBIGUOUS_CALL_TARGET,
            ),
        }
        for name, (events, reason) in cases.items():
            with self.subTest(name):
                self.assert_stops(events, reason)

    def test_kakan_without_a_matching_pon_stops(self) -> None:
        events = until(all_action_families_game(), "kakan", after=True)
        events[-1] = dict(events[-1], consumed=["2p", "2p", "9p"])
        self.assert_stops(events, UnsupportedReason.AMBIGUOUS_KAKAN_SOURCE_PON)


if __name__ == "__main__":
    unittest.main()
