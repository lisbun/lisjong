import unittest
from dataclasses import replace

from lisjong.belief.canonical_axes import tile_type_from_index, tile_type_index
from lisjong.belief.wait_evidence import _shapes, explain_wait_shapes
from lisjong.belief.wait_shape_support import wait_shape_support
from lisjong.policy_contract import (
    Discard,
    MeldKind,
    OwnHandState,
    PlayerPublicState,
    PolicyInput,
    PublicMeld,
    RiichiState,
    RoundState,
    Seat,
    Tile,
    TileCategory,
    TileType,
    Wind,
)

SELF, OTHER, THIRD, _ = Seat


def man(n, red=False):
    return Tile(TileType(TileCategory.MANZU, n), red)


def position(sevens=4, eights=3):
    held = (man(8),) + tuple(Tile(tile_type_from_index(i)) for i in range(9, 22))
    hand = OwnHandState(held, man(8))
    pool = [man(7)] * sevens + [man(8)] * (eights - 1)
    empty = PlayerPublicState(25000, (), (), RiichiState.NONE)
    river = tuple(Discard(t, False, n, None) for n, t in enumerate(pool))
    return PolicyInput(
        SELF,
        RoundState(Wind.EAST, 1, SELF, 0, 0, (man(1),), 60),
        (empty, empty, replace(empty, discards=river), empty),
        hand,
    )


class EvidenceTest(unittest.TestCase):
    def test_wall(self):
        row = explain_wait_shapes(position(), man(8), OTHER)
        self.assertEqual(row.unseen, 1)
        self.assertEqual(row.remaining_shapes, ("tanki", "chiitoitsu"))
        by_name = {x.shape: x for x in row.shapes}
        for name in ("kanchan", "ryanmen_high_side"):
            self.assertEqual(by_name[name].reason, "shortage")
            self.assertEqual(
                [n.tile for n in by_name[name].needs if not n.unseen],
                [man(7).tile_type],
            )
        self.assertEqual(by_name["penchan"].reason, "rank")
        self.assertEqual(by_name["shanpon"].needs[0].required, 2)
        self.assertIn(
            "shanpon",
            explain_wait_shapes(position(eights=2), man(8), OTHER).remaining_shapes,
        )
        self.assertEqual(
            set(
                explain_wait_shapes(position(sevens=3), man(8), OTHER).remaining_shapes
            ),
            {"kanchan", "ryanmen_high_side", "tanki", "chiitoitsu"},
        )

    def test_red_called_once(self):
        state = position()
        first, b, c, d = state.players
        five = man(5, True)
        call = PublicMeld(MeldKind.CHI, (man(3), man(4), five), SELF, five)
        a = replace(first, discards=(Discard(five, False, 6, OTHER),))
        b = replace(b, melds=(call,))
        state = replace(state, players=(a, b, c, d))
        row = explain_wait_shapes(state, man(8), OTHER)
        self.assertEqual(row.remaining_shapes, ("tanki",))
        self.assertIn(
            "chiitoitsu", explain_wait_shapes(state, man(8), THIRD).remaining_shapes
        )
        hand = replace(
            state.own_hand,
            concealed_tiles=(man(5), *state.own_hand.concealed_tiles[:-1]),
        )
        self.assertEqual(
            explain_wait_shapes(replace(state, own_hand=hand), man(5), OTHER).unseen, 2
        )
        with self.assertRaises(ValueError):
            explain_wait_shapes(replace(state, players=(first, b, c, d)), man(8), OTHER)

    def test_discard_identity(self):
        p = position(3)
        a, b, c, d = p.players
        first = c.discards[0]
        duplicate = replace(c, discards=c.discards + (first,))
        gap = replace(c, discards=c.discards[1:])
        for players in [
            (a, b, duplicate, d),
            (a, replace(b, discards=(first,)), c, d),
            (a, b, gap, d),
        ]:
            with self.assertRaises(ValueError):
                explain_wait_shapes(replace(p, players=players), man(8), OTHER)

    def test_special_shapes(self):
        counts = [4] * 34

        def shapes(index=0, melds=0):
            return {
                v.shape: v.reason
                for v in _shapes(tile_type_from_index(index), tuple(counts), melds)
            }

        self.assertIsNone(shapes()["kokushi_thirteen"])
        self.assertEqual(shapes(0, 1)["kokushi_single"], "meld")
        counts[0] = 0
        self.assertIsNone(shapes()["kokushi_single"])
        self.assertEqual(shapes()["kokushi_thirteen"], "shortage")
        counts[8] = 0
        self.assertEqual(shapes()["kokushi_single"], "shortage")
        counts[:] = [1] * 34
        self.assertEqual(shapes()["kokushi_single"], "pairs")
        self.assertEqual(shapes()["chiitoitsu"], "pairs")
        self.assertIsNone(shapes()["kokushi_thirteen"])
        self.assertEqual(shapes(3, 4)["kanchan"], "no_meld_slot")

    def test_normal_requirements_match_existing_support(self):
        for n in range(34):
            t = tile_type_from_index(n)
            for low in range(34):
                counts = tuple(int(i != low) * 2 for i in range(34))
                reference = wait_shape_support(t, counts)
                for x in _shapes(t, counts, 0)[:6]:
                    self.assertEqual(x.reason is None, getattr(reference, x.shape))
                    for need in x.needs:
                        self.assertEqual(
                            need.unseen, counts[tile_type_index(need.tile)]
                        )
                    if x.reason == "shortage":
                        self.assertTrue(any(v.unseen < v.required for v in x.needs))

    def test_invalid_or_missing(self):
        p = position()
        for state, t, s in [
            (position(5), man(8), OTHER),
            (p, man(8), SELF),
            (p, man(5), OTHER),
            (replace(p, round=replace(p.round, dora_indicators=())), man(8), OTHER),
        ]:
            with self.assertRaises(ValueError):
                explain_wait_shapes(state, t, s)
        with self.assertRaises(TypeError):
            explain_wait_shapes(p, man(8), None)
