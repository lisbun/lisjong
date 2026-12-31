"""打牌後の安全牌枚数。公開された履歴と自席の手牌だけを使う。"""

import unittest
from dataclasses import replace

from lisjong.belief.remaining_safe_tiles import derive_remaining_safe_tiles
from lisjong.belief.riichi_safe_tiles import RIICHI_SAFE_TILE_RULE_ASSUMPTION
from lisjong.policy_contract import (
    Discard,
    DiscardAction,
    OwnHandState,
    PlayerPublicState,
    PolicyInput,
    RiichiState,
    RoundState,
    Seat,
    Tile,
    TileCategory,
    TileType,
    Wind,
)

MANZU = TileCategory.MANZU
PINZU = TileCategory.PINZU
HONOR = TileCategory.HONOR


def tile(category, rank, *, red=False):
    return Tile(TileType(category, rank), is_red=red)


def discard(value, order, *, called_by=None):
    return Discard(value, False, order, called_by)


def player_state(*, discards):
    return PlayerPublicState(25000, discards, (), RiichiState.NONE)


FIVE = tile(MANZU, 5)
RED = tile(MANZU, 5, red=True)
PAIR = tile(PINZU, 2)
OTHER = tile(HONOR, 6)
SELF = Seat.SEAT_2
DRAW = DiscardAction(SELF, RED, True)
RULE = RIICHI_SAFE_TILE_RULE_ASSUMPTION


def position():
    tiles = (
        *(tile(MANZU, n) for n in range(1, 10)),
        tile(PINZU, 1),
        PAIR,
        PAIR,
        tile(PINZU, 3),
        RED,
    )
    players = (
        player_state(
            discards=(discard(FIVE, 0, called_by=Seat.SEAT_1), discard(FIVE, 4))
        ),
        player_state(discards=(discard(OTHER, 1),)),
        player_state(discards=(discard(tile(HONOR, 7), 2),)),
        player_state(discards=(discard(PAIR, 3),)),
    )
    return PolicyInput(
        SELF,
        RoundState(Wind.EAST, 1, Seat.SEAT_0, 0, 0, (OTHER,), 65),
        players,
        OwnHandState(tiles, RED),
    )


class RemainingSafeTilesTest(unittest.TestCase):
    def test_seats_counts_and_draw(self):
        p = position()
        result = derive_remaining_safe_tiles(p, DRAW)
        self.assertEqual([int(x.opponent) for x in result], [0, 1, 3])
        self.assertEqual([x.count for x in result], [1, 0, 2])
        self.assertEqual(result[0].tiles, (FIVE,))
        self.assertEqual(result[2].tiles, (PAIR, PAIR))
        cut = DiscardAction(SELF, PAIR, False)
        other = derive_remaining_safe_tiles(p, cut)
        self.assertCountEqual(other[0].tiles, [RED, FIVE])
        self.assertEqual(other[2].count, 1)
        self.assertEqual(len(p.own_hand.concealed_tiles), 14)

    def test_only_called_discard_and_red_normalization(self):
        p = position()
        first, *rest = p.players
        first = replace(first, discards=first.discards[:1])
        result = derive_remaining_safe_tiles(
            replace(p, players=(first, *rest)), DiscardAction(SELF, FIVE, False)
        )
        self.assertEqual(result[0].tiles, (RED,))

    def test_passed_only_when_accepted_position_known_and_rule_verified(self):
        p = position()
        for status, order, expected in (
            (RiichiState.ACCEPTED, 1, 3),
            (RiichiState.DECLARED, 1, 0),
            (RiichiState.ACCEPTED, None, 0),
        ):
            a, b, c, d = p.players
            b = replace(b, riichi=status, riichi_declaration_discard_order=order)
            value = replace(p, players=(a, b, c, d))
            self.assertEqual(derive_remaining_safe_tiles(value, DRAW)[1].count, 0)
            result = derive_remaining_safe_tiles(value, DRAW, riichi_rule=RULE)
            self.assertEqual([x.count for x in result], [1, expected, 2])

    def test_invalid_actions_or_unknown_rules(self):
        p = position()
        for action in (
            replace(DRAW, actor=Seat.SEAT_0),
            replace(DRAW, tile=FIVE),
            DiscardAction(SELF, OTHER, False),
            replace(DRAW, tsumogiri=False),
        ):
            with self.assertRaises(ValueError):
                derive_remaining_safe_tiles(p, action)
        with self.assertRaises(ValueError):
            derive_remaining_safe_tiles(p, DRAW, riichi_rule="unknown")
        with self.assertRaises(ValueError):
            derive_remaining_safe_tiles(
                replace(p, own_hand=OwnHandState((RED,), RED)), DRAW
            )

    def test_ambiguous_cross_seat_order_cannot_prove_passage(self):
        p = position()
        a, b, c, d = p.players
        b = replace(b, riichi=RiichiState.ACCEPTED, riichi_declaration_discard_order=1)
        d = player_state(discards=(discard(PAIR, 1),))
        value = replace(p, players=(a, b, c, d))
        self.assertEqual(derive_remaining_safe_tiles(value, DRAW)[1].count, 0)
        with self.assertRaises(ValueError):
            derive_remaining_safe_tiles(value, DRAW, riichi_rule=RULE)

    def test_no_future_pass_assumption_on_candidate_pair(self):
        p = position()
        a, b, c, d = p.players
        b = replace(b, riichi=RiichiState.ACCEPTED, riichi_declaration_discard_order=1)
        d = player_state(discards=())
        value = replace(p, players=(a, b, c, d))
        result = derive_remaining_safe_tiles(
            value, DiscardAction(SELF, PAIR, False), riichi_rule=RULE
        )
        self.assertNotIn(PAIR, result[1].tiles)
