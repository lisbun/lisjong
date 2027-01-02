"""放銃率モデルの入力と、切れる牌（lisbun/lisjong#421、実行票v2）。"""

import dataclasses
import subprocess
import sys
import unittest

from record_fixtures import chi, dahai, pon, reach, reach_accepted, start_kyoku, tsumo

from lisjong.candidate_boundary import FORBIDDEN_LISJONG_MODULES
from lisjong.deal_in.estimate import ZeroReason
from lisjong.deal_in.features import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    FEATURE_SCALES,
    TILE_CLASSES,
    TILE_TYPES,
    discardable_tiles,
    encode,
    shape_masks,
    tile_classes,
)
from lisjong.deal_in.rules import certain_ron_illegal_tile_types
from lisjong.policy_contract import Seat
from lisjong.policy_contract.wind import Wind
from lisjong.records.discards import recorded_discards
from lisjong.records.mjai_tiles import tile_from_mjai


def hand(text: str) -> list[str]:
    return text.split()


HANDS = [
    hand("1m 2m 3m 4m 5mr 5m 6m 9p 9p 1s 2s E S"),
    hand("1p 1p 2p 4p 6p 7m 9m 1s 6s E S W N"),
    hand("1m 4m 8m 8m 3p 5p 8p 7s 8s E P F C"),
    hand("2m 5m 9m 2p 6p 9p 3s 6s S W N P F"),
]


def turn(actor: int, pai: str) -> list[dict]:
    return [tsumo(actor, pai), dahai(actor, pai, tsumogiri=True)]


def last(events):
    return list(recorded_discards(events))[-1]


def names(tiles) -> set[str]:
    wanted = {name: tile_from_mjai(name) for name in ("5mr", "5m", "2m", "3m", "6m")}
    return {name for name, tile in wanted.items() if tile in tiles}


def encoded(recorded, opponent: int) -> dict[str, int]:
    seat = Seat(opponent)
    activity = next(a for a in recorded.activities if a.opponent == seat)
    zeros = certain_ron_illegal_tile_types(
        recorded.policy_input, seat, history_complete=True
    )
    row = encode(recorded.policy_input, seat, activity, zeros)
    return dict(zip(FEATURE_NAMES, row, strict=True))


def index(name: str) -> int:
    return TILE_TYPES.index(tile_from_mjai(name).tile_type)


class EncodeTests(unittest.TestCase):
    EVENTS = [
        start_kyoku(hands=HANDS),
        *turn(0, "W"),
        *turn(1, "3m"),
        tsumo(2, "5pr"),
        reach(2),
        dahai(2, "P"),
        reach_accepted(2),
        *turn(3, "C"),
        *turn(0, "7s"),
    ]

    def test_layout_is_unique_and_scaled(self) -> None:
        self.assertEqual(len(set(FEATURE_NAMES)), FEATURE_COUNT)
        self.assertEqual(len(FEATURE_SCALES), FEATURE_COUNT)
        self.assertTrue(all(scale > 0 for scale in FEATURE_SCALES))

    def test_public_facts_are_encoded(self) -> None:
        row = encoded(last(self.EVENTS), 2)
        for name, value in {
            f"own_hand:{index('5m')}": 2,
            "red_own:0": 1,
            "red_unseen:0": 0,
            "red_unseen:1": 1,
            f"target_early_tedashi:{index('P')}": 1,
            f"target_riichi_tile:{index('P')}": 1,
            f"target_last_tedashi:{index('P')}": 1,
            f"passed_after_riichi:{index('C')}": 1,
            f"passed_after_riichi:{index('3m')}": 0,
            f"self_early_tsumogiri:{index('W')}": 1,
            f"other1_early_tsumogiri:{index('C')}": 1,
            f"other2_early_tsumogiri:{index('3m')}": 1,
            f"dora:{index('1s')}": 1,
            "target_riichi": 1,
            "self_riichi": 0,
            "riichi_sticks": 1,
            "target_score": 48,
            "turn": 2,
            "remaining_draws": 65,
            "target_wind_2": 1,
            "target_position_2": 1,
        }.items():
            with self.subTest(name):
                self.assertEqual(row[name], value)

    def test_south_three_and_all_last_have_their_own_conditions(self) -> None:
        recorded = last(self.EVENTS)

        def flags(wind, number, scores, sticks=0, honba=0, dealer=Seat.SEAT_0):
            public = recorded.policy_input
            players = tuple(
                dataclasses.replace(player, score=score)
                for player, score in zip(public.players, scores, strict=True)
            )
            state = dataclasses.replace(
                public.round,
                round_wind=wind,
                hand_number=number,
                riichi_sticks=sticks,
                honba=honba,
                dealer_seat=dealer,
            )
            changed = dataclasses.replace(public, players=players, round=state)
            row = encoded(dataclasses.replace(recorded, policy_input=changed), 2)
            found = {
                name for name in row if name[:6] in ("south3", "all_la") and row[name]
            }
            return row["after_east"], found

        level = (25000, 25000, 25000, 25000)
        self.assertEqual(flags(Wind.EAST, 4, level), (0, set()))
        self.assertEqual(flags(Wind.EAST, 3, level), (0, set()))
        self.assertEqual(flags(Wind.SOUTH, 2, level), (1, set()))
        for wind, number, stage in (
            (Wind.SOUTH, 3, "south3"),
            (Wind.SOUTH, 4, "all_last"),
            (Wind.WEST, 1, "all_last"),
            (Wind.WEST, 3, "all_last"),
        ):
            for scores, sticks, honba, expected in (
                ((20000, 20000, 40000, 20000), 0, 0, {"target_top"}),
                # 1,000点の和了では並ぶだけ。供託か本場があれば上回る。
                ((30000, 24000, 29000, 17000), 0, 0, {"target_within_mangan"}),
                ((30000, 23000, 29000, 17000), 1, 0, {"target_cheap_win"}),
                ((30000, 24000, 29000, 17000), 0, 1, {"target_cheap_win"}),
                ((40000, 20000, 20000, 20000), 0, 0, set()),
            ):
                with self.subTest(wind=wind, number=number, scores=scores):
                    self.assertEqual(
                        flags(wind, number, scores, sticks, honba),
                        (1, {stage, *(f"{stage}_{x}" for x in expected)}),
                    )
        self.assertIn(
            "all_last_target_dealer", flags(Wind.WEST, 3, level, dealer=Seat.SEAT_2)[1]
        )

    def test_ambiguous_live_wall_count_is_not_used(self) -> None:
        recorded = last(self.EVENTS)
        public = recorded.policy_input
        other = dataclasses.replace(
            public,
            round=dataclasses.replace(public.round, live_wall_tiles_remaining=79),
        )
        self.assertEqual(
            encoded(recorded, 2),
            encoded(dataclasses.replace(recorded, policy_input=other), 2),
        )

    def test_hidden_hands_never_change_the_input(self) -> None:
        # 判断者以外の3人の手牌を入れ替える。河に出る牌は全員の手牌によらない。
        events = [start_kyoku(hands=HANDS), *turn(0, "W")]
        swapped = [
            start_kyoku(hands=[HANDS[0], HANDS[2], HANDS[3], HANDS[1]]),
            *events[1:],
        ]
        for opponent in (1, 2, 3):
            self.assertEqual(
                encoded(last(events), opponent), encoded(last(swapped), opponent)
            )

    def test_wrong_activity_is_rejected(self) -> None:
        recorded = last(self.EVENTS)
        with self.assertRaises(ValueError):
            encode(recorded.policy_input, Seat.SEAT_1, recorded.activities[1], {})

    def test_impossible_shapes_follow_the_visible_tiles(self) -> None:
        masks = shape_masks(last(self.EVENTS).policy_input, Seat.SEAT_1, {})
        # 字牌は双ポンと単騎（国士を含む）だけ。1mは低い側・双ポン・単騎。
        self.assertEqual(masks[index("N")], 0b11000)
        self.assertEqual(masks[index("1m")], 0b11010)

    def test_a_certain_zero_tile_has_no_shape(self) -> None:
        public = last(self.EVENTS).policy_input
        free = shape_masks(public, Seat.SEAT_1, {})
        zeros = {
            TILE_TYPES[index("N")]: ZeroReason.OWN_DISCARD,
            TILE_TYPES[index("5p")]: ZeroReason.PASSED_AFTER_RIICHI,
        }
        masks = shape_masks(public, Seat.SEAT_1, zeros)
        for name in ("N", "5p"):
            self.assertNotEqual(free[index(name)], 0)
            self.assertEqual(masks[index(name)], 0)
        self.assertEqual(masks[index("1m")], free[index("1m")])


class DiscardableTests(unittest.TestCase):
    def test_every_hand_tile_after_a_draw(self) -> None:
        recorded = last([start_kyoku(hands=HANDS), *turn(0, "W")])
        tiles = discardable_tiles(recorded.policy_input)
        self.assertEqual(tiles, set(recorded.policy_input.own_hand.concealed_tiles))
        self.assertLessEqual({"5m", "5mr"}, names(tiles))

    def test_only_the_drawn_tile_after_riichi(self) -> None:
        events = [
            start_kyoku(hands=HANDS),
            tsumo(0, "W"),
            reach(0),
            dahai(0, "W", tsumogiri=True),
            reach_accepted(0),
            *turn(1, "C"),
            *turn(2, "C"),
            *turn(3, "C"),
            *turn(0, "7s"),
        ]
        self.assertEqual(
            discardable_tiles(last(events).policy_input), {tile_from_mjai("7s")}
        )

    def test_swap_calling_is_excluded_right_after_a_call(self) -> None:
        def after(call) -> set[str]:
            events = [
                start_kyoku(hands=HANDS),
                *turn(0, "W"),
                *turn(1, "C"),
                *turn(2, "C"),
                *turn(3, call["pai"]),
                call,
                dahai(0, "E"),
            ]
            return names(discardable_tiles(last(events).policy_input))

        # 3mを4m5mで鳴くと、3mと6mは切れない。赤5mは残っている。
        self.assertEqual(after(chi(0, 3, "3m", ["4m", "5m"])), {"5mr", "2m"})
        # 4mを5m6mで鳴く: 4mと7m。嵌張で鳴く時は現物だけ。
        self.assertEqual(after(chi(0, 3, "4m", ["5m", "6m"])), {"5mr", "2m", "3m"})
        self.assertEqual(after(chi(0, 3, "5m", ["4m", "6m"])), {"2m", "3m"})
        self.assertEqual(after(pon(0, 3, "5m", ["5m", "5mr"])), {"2m", "3m", "6m"})


class TileClassTests(unittest.TestCase):
    def test_suji_and_visible_honors(self) -> None:
        recorded = last(
            [
                start_kyoku(hands=HANDS),
                *turn(0, "W"),
                *turn(1, "4s"),
                *turn(2, "C"),
                *turn(3, "C"),
                *turn(0, "W"),
            ]
        )
        seat = Seat.SEAT_1
        zeros = {tile_from_mjai("7p").tile_type: ZeroReason.PASSED_AFTER_RIICHI}
        classes = tile_classes(recorded.policy_input, seat, zeros)
        for tile, expected in {
            "1s": "19_suji",
            "7s": "37_suji",
            "2s": "28_no_suji",
            "4p": "456_half_suji",
            "5p": "456_no_suji",
            "E": "honor_visible1",
            "W": "honor_visible2",
            "P": "honor_visible0",
        }.items():
            with self.subTest(tile):
                self.assertEqual(TILE_CLASSES[classes[index(tile)]], expected)


class BoundaryTests(unittest.TestCase):
    def test_features_never_load_truth_or_torch(self) -> None:
        code = (
            "import sys, lisjong.deal_in.features\n"
            f"forbidden = {FORBIDDEN_LISJONG_MODULES!r} + ('torch',)\n"
            "loaded = [name for name in sys.modules "
            "if any(name == f or name.startswith(f + '.') for f in forbidden)]\n"
            "assert not loaded, loaded\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_row_builder_is_forbidden_for_policy_candidates(self) -> None:
        self.assertIn("lisjong.deal_in.examples", FORBIDDEN_LISJONG_MODULES)


if __name__ == "__main__":
    unittest.main()
