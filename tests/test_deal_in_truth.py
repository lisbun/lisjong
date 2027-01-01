"""放銃率の正解（lisbun/lisjong#421）。手作りの合成局面だけを使う。"""

import unittest
from collections import Counter
from fractions import Fraction

from lisjong.belief.ron_legal_ground_truth import MissedRonState, RonSeatContext
from lisjong.deal_in.estimate import DEAL_IN_TILES, DealInShape, point_band
from lisjong.deal_in.truth import (
    DealInFullState,
    _full_inventory,
    _ura_outcomes,
    deal_in_truth,
)
from lisjong.hand_evaluation.scoring import (
    RiichiStatus,
    ScoringBackendUnavailableError,
    require_scoring_backend,
)
from lisjong.policy_contract import (
    MeldKind,
    PublicMeld,
    Seat,
    Tile,
    TileCategory,
    TileType,
    Wind,
)

try:
    require_scoring_backend()
except ScoringBackendUnavailableError:
    _NATIVE = False
else:
    _NATIVE = True

_SUITS = {
    "m": TileCategory.MANZU,
    "p": TileCategory.PINZU,
    "s": TileCategory.SOUZU,
    "z": TileCategory.HONOR,
}
NONE = RiichiStatus.NONE
RIICHI = RiichiStatus.RIICHI


def tiles(text: str) -> tuple[Tile, ...]:
    """`"340m"`のような表記。0は赤5。"""
    result, ranks = [], []
    for char in text:
        if char.isdigit():
            ranks.append(int(char))
            continue
        for rank in ranks:
            result.append(Tile(TileType(_SUITS[char], rank or 5), is_red=rank == 0))
        ranks = []
    return tuple(result)


def tile(text: str) -> Tile:
    (value,) = tiles(text)
    return value


def meld(kind: MeldKind, text: str) -> PublicMeld:
    values = tiles(text)
    if kind is MeldKind.ANKAN:
        return PublicMeld(kind, values, None, None)
    return PublicMeld(kind, values, Seat.SEAT_0, values[0])


def state(
    hand: str,
    *,
    melds: tuple[PublicMeld, ...] = (),
    river: str = "",
    observer: str = "",
    dora: str = "1z",
    riichi: RiichiStatus = NONE,
    ippatsu: bool = False,
    missed: MissedRonState = MissedRonState.NONE,
    last: bool = False,
    dealer: Seat = Seat.SEAT_0,
) -> DealInFullState:
    """判断者は席0、相手は席1。残りの手牌は、使える牌を決まった順に配る。"""
    inventory = _full_inventory()
    concealed = tiles(hand)
    # 鳴いた牌は席0の河にある。
    called = tuple(m.called_tile for m in melds if m.called_tile is not None)
    inventory.subtract(concealed + tiles(river) + tiles(dora) + tiles(observer))
    for m in melds:
        inventory.subtract(m.tiles)
    assert min(inventory.values()) >= 0

    def deal(count: int) -> tuple[Tile, ...]:
        # 字牌・大きい数の牌から配り、テストで見る牌をなるべく残す。
        dealt = []
        for value in reversed(DEAL_IN_TILES):
            while inventory[value] > 1 and len(dealt) < count:
                inventory[value] -= 1
                dealt.append(value)
        assert len(dealt) == count
        return tuple(dealt)

    own = tiles(observer)
    return DealInFullState(
        observer=Seat.SEAT_0,
        opponent=Seat.SEAT_1,
        dealer_seat=dealer,
        prevailing_wind=Wind.EAST,
        concealed=(own + deal(14 - len(own)), concealed, deal(13), deal(13)),
        melds=((), melds, (), ()),
        rivers=(called, tiles(river), (), ()),
        dora_indicators=tiles(dora),
        is_last_discard=last,
        context=RonSeatContext(missed, riichi, ippatsu),
    )


def rows(truth):
    return {row.tile: row for row in truth.rows}


def shapes(truth) -> dict[Tile, DealInShape]:
    return {row.tile: row.shape for row in truth.rows if row.shape is not None}


@unittest.skipUnless(_NATIVE, "native scoring core is not installed")
class ShapeTests(unittest.TestCase):
    """待ち形。立直を付け、役の有無に左右されないようにする。"""

    def assert_shapes(self, hand: str, expected: dict[str, DealInShape], **kwargs):
        truth = deal_in_truth(state(hand, riichi=RIICHI, **kwargs))
        self.assertEqual(
            shapes(truth), {tile(key): value for key, value in expected.items()}
        )
        self.assertTrue(truth.tenpai)

    def test_ryanmen_has_a_low_and_a_high_side(self) -> None:
        self.assert_shapes(
            "45m123456p789s11z",
            {"3m": DealInShape.SEQUENCE_LOW, "6m": DealInShape.SEQUENCE_HIGH},
            dora="4z",
        )

    def test_penchan_is_part_of_the_sequence_shapes(self) -> None:
        self.assert_shapes(
            "12m123456p789s11z", {"3m": DealInShape.SEQUENCE_HIGH}, dora="4z"
        )
        self.assert_shapes(
            "89m123456p789s11z", {"7m": DealInShape.SEQUENCE_LOW}, dora="4z"
        )

    def test_kanchan_covers_red_and_plain_five(self) -> None:
        self.assert_shapes(
            "46m123456p789s11z",
            {"5m": DealInShape.KANCHAN, "0m": DealInShape.KANCHAN},
            dora="4z",
        )

    def test_shanpon(self) -> None:
        self.assert_shapes(
            "33m77m123456p789s",
            {"3m": DealInShape.SHANPON, "7m": DealInShape.SHANPON},
        )

    def test_tanki_chiitoitsu_and_kokushi_are_other(self) -> None:
        self.assert_shapes("123m123456p789s6z", {"6z": DealInShape.OTHER}, dora="4z")
        self.assert_shapes("1122m3344p5566s7z", {"7z": DealInShape.OTHER}, dora="4z")
        self.assert_shapes("19m19p19s1234566z", {"7z": DealInShape.OTHER}, dora="4z")
        truth = deal_in_truth(state("19m19p19s1234567z", riichi=RIICHI, dora="4z"))
        self.assertEqual(len(shapes(truth)), 13)
        self.assertEqual(set(shapes(truth).values()), {DealInShape.OTHER})

    def test_overlapping_shapes_use_the_smaller_number(self) -> None:
        # 3334m: 33を雀頭にすると34の両面、333を刻子にすると4の単騎。
        self.assert_shapes(
            "3334m123456p789s",
            {
                "2m": DealInShape.SEQUENCE_LOW,
                "5m": DealInShape.SEQUENCE_HIGH,
                "0m": DealInShape.SEQUENCE_HIGH,
                "4m": DealInShape.OTHER,
            },
        )
        # 2mは、22+34の両面の低い側と、234+2の単騎の両方に当てはまる。
        truth = deal_in_truth(state("2234m345p678p555s", riichi=RIICHI, dora="4z"))
        self.assertIs(shapes(truth)[tile("2m")], DealInShape.SEQUENCE_LOW)

    def test_wait_using_all_four_own_copies_is_not_a_wait(self) -> None:
        truth = deal_in_truth(state("1111m123456p789s"))
        self.assertFalse(truth.tenpai)
        self.assertEqual(shapes(truth), {})


@unittest.skipUnless(_NATIVE, "native scoring core is not installed")
class RonLegalityTests(unittest.TestCase):
    HAND = "45m123456p789s11z"

    def test_no_yaku_is_tenpai_without_ron(self) -> None:
        pon = meld(MeldKind.PON, "999s")
        truth = deal_in_truth(state("45m123456p11z", melds=(pon,), dora="4z"))
        self.assertTrue(truth.tenpai)
        self.assertEqual(shapes(truth), {})
        # 河底なら、同じ手でも河底の役でロンできる。
        last = deal_in_truth(state("45m123456p11z", melds=(pon,), dora="4z", last=True))
        self.assertEqual(set(shapes(last)), {tile("3m"), tile("6m")})

    def test_yakuhai_makes_only_one_side_of_shanpon_legal(self) -> None:
        pon = meld(MeldKind.PON, "999s")
        truth = deal_in_truth(state("22m123456p55z", melds=(pon,), dora="4z"))
        self.assertEqual(shapes(truth), {tile("5z"): DealInShape.SHANPON})

    def test_discard_furiten_blocks_every_wait(self) -> None:
        truth = deal_in_truth(state(self.HAND, river="3m", riichi=RIICHI, dora="4z"))
        self.assertTrue(truth.tenpai)
        self.assertTrue(truth.furiten)
        self.assertEqual(shapes(truth), {})

    def test_missed_ron_blocks_every_wait(self) -> None:
        for missed, riichi in (
            (MissedRonState.TEMPORARY, NONE),
            (MissedRonState.RIICHI, RIICHI),
        ):
            with self.subTest(missed=missed):
                truth = deal_in_truth(
                    state(self.HAND, missed=missed, riichi=riichi, dora="4z")
                )
                self.assertTrue(truth.furiten)
                self.assertEqual(shapes(truth), {})

    def test_noten_has_no_ron(self) -> None:
        truth = deal_in_truth(state("1479m258p369s123z"))
        self.assertFalse(truth.tenpai)
        self.assertFalse(truth.furiten)
        self.assertEqual(shapes(truth), {})

    def test_riichi_without_tenpai_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            deal_in_truth(state("1479m258p369s123z", riichi=RIICHI))

    def test_impossible_tiles_are_excluded_not_zero(self) -> None:
        # 相手が赤5pを持つので、赤5pは切れない。通常の5pは切れる。
        truth = rows(deal_in_truth(state("45m123406p789s11z", dora="4z")))
        self.assertFalse(truth[tile("0p")].available)
        self.assertTrue(truth[tile("5p")].available)
        # 待ち牌が全て見えている場合も除く。
        gone = deal_in_truth(state(self.HAND, dora="3333m", riichi=RIICHI))
        self.assertIn(tile("3m").tile_type, gone.structural_waits)
        self.assertFalse(rows(gone)[tile("3m")].available)
        self.assertIsNone(rows(gone)[tile("3m")].shape)

    def test_red_five_changes_the_band_but_not_the_shape(self) -> None:
        truth = rows(deal_in_truth(state("46m234567p678s22p", dora="4z")))
        plain, red = truth[tile("5m")], truth[tile("0m")]
        self.assertEqual(plain.shape, red.shape)
        self.assertLess(plain.expected_points, red.expected_points)


@unittest.skipUnless(_NATIVE, "native scoring core is not installed")
class PointTests(unittest.TestCase):
    def test_points_without_riichi_are_a_single_band(self) -> None:
        # 平和・断幺九のロンは2翻30符。子は2,000点、親は2,900点。
        hand = "34m234567p678s22s"
        child = rows(deal_in_truth(state(hand, dora="4z")))[tile("2m")]
        self.assertEqual(child.expected_points, 2000)
        self.assertEqual(child.bands, (0, 1, 0, 0, 0, 0, 0))
        dealer = rows(deal_in_truth(state(hand, dora="4z", dealer=Seat.SEAT_1)))
        self.assertEqual(dealer[tile("2m")].expected_points, 2900)
        self.assertEqual(dealer[tile("2m")].bands, (0, 1, 0, 0, 0, 0, 0))

    def test_ippatsu_and_houtei_raise_the_value(self) -> None:
        hand = "34m234567p678s22s"

        def points(**kwargs) -> Fraction:
            truth = rows(deal_in_truth(state(hand, dora="4z", **kwargs)))
            return truth[tile("2m")].expected_points

        base = points(riichi=RIICHI)
        self.assertGreater(base, points())
        self.assertGreater(points(riichi=RIICHI, ippatsu=True), base)
        self.assertGreater(points(riichi=RIICHI, last=True), base)
        self.assertGreater(points(last=True), points())

    def test_ura_dora_average_matches_direct_enumeration(self) -> None:
        full = state("34m234567p678s22s", dora="4z", riichi=RIICHI, observer="2m")
        row = rows(deal_in_truth(full))[tile("2m")]
        self.assertEqual(sum(row.bands), 1)
        self.assertGreater(sum(1 for band in row.bands if band), 1)

        # 見えていない牌を1枚ずつ数えて、裏ドラの枚数の確率を確かめる。
        # 立直・平和・断幺九の3翻30符3,900点に、裏1枚8,000（7,700）、2枚8,000、
        # 3枚12,000。
        wall = _full_inventory()
        for seat in range(4):
            wall.subtract(full.concealed[seat])
        wall.subtract(full.dora_indicators)
        hand = Counter(t.tile_type for t in full.concealed[1] + tiles("2m"))
        by_count: Counter[int] = Counter()
        for value, count in wall.items():
            kind = value.tile_type
            if kind.category is TileCategory.HONOR:
                continue  # 手牌に字牌はないので、字牌の表示は0枚
            following = TileType(kind.category, kind.rank % 9 + 1)
            by_count[hand[following]] += count
        by_count[0] += sum(
            count
            for value, count in wall.items()
            if value.tile_type.category is TileCategory.HONOR
        )
        payment = {0: 3900, 1: 7700, 2: 8000, 3: 12000}
        total = sum(by_count.values())
        expected = Fraction(
            sum(payment[ura] * count for ura, count in by_count.items()), total
        )
        self.assertEqual(row.expected_points, expected)

    def test_multiple_ura_indicators_are_drawn_without_replacement(self) -> None:
        pool = Counter({tile("1m"): 2, tile("9m"): 1})
        hand = Counter({tile("2m").tile_type: 1})
        outcomes = _ura_outcomes(pool, hand, 2)
        self.assertEqual(
            {total: probability for total, (probability, _) in outcomes.items()},
            {1: Fraction(2, 3), 2: Fraction(1, 3)},
        )
        with self.assertRaises(ValueError):
            _ura_outcomes(pool, hand, 4)

    def test_ankan_riichi_uses_one_ura_per_indicator(self) -> None:
        kan = meld(MeldKind.ANKAN, "9999s")
        truth = rows(
            deal_in_truth(
                state("34m234567p22s", melds=(kan,), dora="44z", riichi=RIICHI)
            )
        )
        self.assertEqual(sum(truth[tile("2m")].bands), 1)


class StateValidationTests(unittest.TestCase):
    def test_counts_and_inventory_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            state("45m123456p789s1z")
        good = state("45m123456p789s11z")
        with self.assertRaises(ValueError):
            DealInFullState(
                observer=Seat.SEAT_1,
                opponent=Seat.SEAT_1,
                dealer_seat=good.dealer_seat,
                prevailing_wind=good.prevailing_wind,
                concealed=good.concealed,
                melds=good.melds,
                rivers=good.rivers,
                dora_indicators=good.dora_indicators,
                is_last_discard=False,
                context=good.context,
            )
        with self.assertRaises(ValueError):
            state(
                "45m123456p11z",
                melds=(meld(MeldKind.PON, "999s"),),
                riichi=RIICHI,
            )

    @unittest.skipUnless(_NATIVE, "native scoring core is not installed")
    def test_fifth_copy_is_rejected(self) -> None:
        good = state("45m123456p789s11z")
        broken = DealInFullState(
            observer=good.observer,
            opponent=good.opponent,
            dealer_seat=good.dealer_seat,
            prevailing_wind=good.prevailing_wind,
            concealed=good.concealed,
            melds=good.melds,
            rivers=(tiles("1111p"), (), (), ()),
            dora_indicators=good.dora_indicators,
            is_last_discard=False,
            context=good.context,
        )
        with self.assertRaises(ValueError):
            deal_in_truth(broken)

    def test_point_bands_do_not_depend_on_rounded_mangan(self) -> None:
        cases = {
            False: {1000: 1, 1600: 1, 2000: 2, 3900: 3, 5200: 4, 7700: 5, 8000: 5,
                    12000: 6, 16000: 7, 32000: 7},
            True: {1500: 1, 2900: 2, 3900: 3, 5800: 4, 7700: 5, 11600: 6, 12000: 6,
                   18000: 7, 48000: 7},
        }  # fmt: skip
        for is_dealer, expected in cases.items():
            for points, band in expected.items():
                with self.subTest(is_dealer=is_dealer, points=points):
                    self.assertEqual(point_band(points, is_dealer=is_dealer), band)
        with self.assertRaises(ValueError):
            point_band(900, is_dealer=False)


if __name__ == "__main__":
    unittest.main()
