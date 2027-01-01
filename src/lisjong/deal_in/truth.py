"""相手の実手牌から作る放銃率の正解。学習と採点だけが使い、推論へ渡さない。

判断者がこの1打で各牌を切ったら相手がロンできるか、できるなら待ち形と点数帯を、
判断時点の完全情報から決める。相手はロンできる時に必ずロンすると仮定する。
構造的な待ち・役・点数の計算は既存の正解builderと`evaluate_win()`に任せる。
"""

import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from lisjong.belief.canonical_axes import tile_type_from_index, wind_for_seat
from lisjong.belief.exact_wait_ground_truth import exact_hand_belief_with_waits
from lisjong.belief.hand_belief import HandBelief
from lisjong.belief.ron_legal_ground_truth import MissedRonState, RonSeatContext
from lisjong.deal_in.estimate import (
    BAND_COUNT,
    DEAL_IN_DEFINITION,
    DEAL_IN_TILES,
    DealInShape,
    point_band,
)
from lisjong.hand_evaluation.scoring import (
    EvaluationStatus,
    RiichiStatus,
    ScoringMeld,
    UraDoraIndicators,
    WinContext,
    WinMethod,
    WinningHand,
    WinSituation,
    evaluate_win,
    require_scoring_backend,
)
from lisjong.policy_contract.meld import MeldKind, PublicMeld
from lisjong.policy_contract.seat import Seat
from lisjong.policy_contract.tile import Tile, TileCategory, TileType
from lisjong.policy_contract.wind import Wind

DEAL_IN_CONTEXT_PROTOCOL = "project-standard-actual-discard-ron-v1"
"""ロン合法条件の版。

判断時点の実際の一発と河底を含む。既存の
`ron_legal_ground_truth.CONTEXT_PROTOCOL`（河底を付けない）とは別の条件であり、
値を混ぜない。
"""

_WIND_COUNT = 4


@dataclass(frozen=True, slots=True)
class DealInFullState:
    """1つの打牌判断の完全情報。4要素の並びは席0〜3。

    `concealed`は判断者だけがツモ後（3n+2枚）で、他の3人は打牌後の枚数とする。
    `rivers`は鳴かれた牌を含む捨て牌すべて。`is_last_discard`は、この打牌が河底牌に
    なるか。`context`は対象の相手の、判断時点で確認済みの状態で、欠測の既定値はない。
    """

    observer: Seat
    opponent: Seat
    dealer_seat: Seat
    prevailing_wind: Wind
    concealed: tuple[tuple[Tile, ...], ...]
    melds: tuple[tuple[PublicMeld, ...], ...]
    rivers: tuple[tuple[Tile, ...], ...]
    dora_indicators: tuple[Tile, ...]
    is_last_discard: bool
    context: RonSeatContext

    def __post_init__(self) -> None:
        for name in ("observer", "opponent", "dealer_seat"):
            if not isinstance(getattr(self, name), Seat):
                raise TypeError(f"{name} must be a Seat")
        if self.observer == self.opponent:
            raise ValueError("opponent must not be the observer")
        if not isinstance(self.prevailing_wind, Wind):
            raise TypeError("prevailing_wind must be a Wind")
        if type(self.is_last_discard) is not bool:
            raise TypeError("is_last_discard must be a bool")
        if not isinstance(self.context, RonSeatContext):
            raise TypeError("context must be a RonSeatContext")
        for name, element in (
            ("concealed", Tile),
            ("melds", PublicMeld),
            ("rivers", Tile),
        ):
            seats = tuple(tuple(values) for values in getattr(self, name))
            if len(seats) != 4:
                raise ValueError(f"{name} must have 4 seats")
            if any(not isinstance(value, element) for seat in seats for value in seat):
                raise TypeError(f"{name} must contain only {element.__name__}")
            object.__setattr__(self, name, seats)
        dora = tuple(self.dora_indicators)
        if any(not isinstance(tile, Tile) for tile in dora):
            raise TypeError("dora_indicators must contain only Tile")
        if not 1 <= len(dora) <= 5:
            raise ValueError("dora_indicators must have 1 to 5 tiles")
        object.__setattr__(self, "dora_indicators", dora)
        for seat in range(4):
            expected = 14 if seat == int(self.observer) else 13
            if len(self.concealed[seat]) + 3 * len(self.melds[seat]) != expected:
                raise ValueError(
                    "concealed tile counts do not match a discard decision"
                )
        riichi = self.context.riichi_status is not RiichiStatus.NONE
        if riichi and any(
            meld.kind is not MeldKind.ANKAN for meld in self.melds[int(self.opponent)]
        ):
            raise ValueError("a riichi player must not have open melds")


@dataclass(frozen=True, slots=True)
class TileDealInTruth:
    """`DEAL_IN_TILES`の1行の正解。

    `available`がFalseの行は存在し得ない牌なので、学習と採点から除く（0にしない）。
    `shape`はロンできない牌で`None`。`bands`と`expected_points`はロンできる牌だけが
    持つ。立直者は裏ドラの平均なので、`bands`は1つの帯に決まらず確率になる。
    `band_points`は帯ごとの「確率×点数」で、合計は`expected_points`に一致する。
    """

    tile: Tile
    available: bool
    shape: DealInShape | None
    bands: tuple[Fraction, ...] | None
    expected_points: Fraction | None
    band_points: tuple[Fraction, ...] | None = None


@dataclass(frozen=True, slots=True)
class DealInTruth:
    """相手1人の正解。`structural_waits`は記録用で、予測の対象ではない。"""

    tenpai: bool
    structural_waits: frozenset[TileType]
    furiten: bool
    rows: tuple[TileDealInTruth, ...]
    definition: str = DEAL_IN_DEFINITION
    context_protocol: str = DEAL_IN_CONTEXT_PROTOCOL


def classify_deal_in_shape(
    structural: HandBelief, tile_type: TileType
) -> DealInShape | None:
    """正解の構造的待ち（重複あり）から、放銃専用の待ち形を1つ選ぶ。待ちでなければ`None`。"""
    penchan = bool(structural.penchan_wait_probability(tile_type))
    if structural.ryanmen_high_side_probability(tile_type) or (
        penchan and tile_type.rank == 3
    ):
        return DealInShape.SEQUENCE_HIGH
    if structural.ryanmen_low_side_probability(tile_type) or (
        penchan and tile_type.rank == 7
    ):
        return DealInShape.SEQUENCE_LOW
    if structural.kanchan_wait_probability(tile_type):
        return DealInShape.KANCHAN
    if structural.shanpon_wait_probability(tile_type):
        return DealInShape.SHANPON
    if structural.tanki_wait_probability(
        tile_type
    ) or structural.kokushi_wait_probability(tile_type):
        return DealInShape.OTHER
    return None


def _full_inventory() -> Counter[Tile]:
    return Counter(
        {
            tile: (1 if tile.is_red else 3 if _is_suited_five(tile) else 4)
            for tile in DEAL_IN_TILES
        }
    )


def _is_suited_five(tile: Tile) -> bool:
    return tile.tile_type.rank == 5 and (
        tile.tile_type.category is not TileCategory.HONOR
    )


def _subtract(inventory: Counter[Tile], tiles) -> None:
    inventory.subtract(tiles)
    if any(count < 0 for count in inventory.values()):
        raise ValueError("the full state exceeds the physical tile inventory")


def _dora_tile_type(indicator: TileType) -> TileType:
    if indicator.category is not TileCategory.HONOR:
        return TileType(indicator.category, indicator.rank % 9 + 1)
    if indicator.rank <= _WIND_COUNT:
        return TileType(TileCategory.HONOR, indicator.rank % _WIND_COUNT + 1)
    return TileType(TileCategory.HONOR, (indicator.rank - 4) % 3 + 5)


def _ura_outcomes(
    pool: Counter[Tile], hand: Counter[TileType], count: int
) -> dict[int, tuple[Fraction, tuple[Tile, ...]]]:
    """裏ドラの枚数ごとの確率と、その枚数になる表示牌の例を返す。

    `pool`から`count`枚を戻さず引く。点数は裏ドラの枚数だけで決まるので、同じ枚数に
    なる組合せは1つの例で代表できる。
    """
    groups: dict[int, list[Tile]] = {}
    for tile in DEAL_IN_TILES:
        value = hand[_dora_tile_type(tile.tile_type)]
        groups.setdefault(value, []).extend([tile] * pool[tile])
    size = sum(len(tiles) for tiles in groups.values())
    if size < count:
        raise ValueError("not enough unseen tiles for the ura dora indicators")
    values = sorted(groups)
    ways: Counter[int] = Counter()
    examples: dict[int, tuple[Tile, ...]] = {}
    for draws in product(*(range(min(count, len(groups[v])) + 1) for v in values)):
        if sum(draws) != count:
            continue
        total = sum(v * n for v, n in zip(values, draws, strict=True))
        ways[total] += math.prod(
            math.comb(len(groups[v]), n) for v, n in zip(values, draws, strict=True)
        )
        examples.setdefault(
            total,
            tuple(
                tile
                for v, n in zip(values, draws, strict=True)
                for tile in groups[v][:n]
            ),
        )
    denominator = math.comb(size, count)
    return {
        total: (Fraction(number, denominator), examples[total])
        for total, number in ways.items()
    }


def _ron_payments(
    state: DealInFullState, tile: Tile, wall: Counter[Tile]
) -> list[tuple[Fraction, int]] | None:
    """(確率, ロン点)の一覧。役がなければ`None`。"""
    seat = int(state.opponent)
    concealed, melds = state.concealed[seat], state.melds[seat]
    if state.context.riichi_status is RiichiStatus.NONE:
        outcomes = [(Fraction(1), ())]
    else:
        # 切る牌が山側の牌を仮定したものなら、裏ドラ表示牌の候補から1枚除く。
        pool = Counter(wall)
        if tile not in state.concealed[int(state.observer)] and pool[tile] > 0:
            pool[tile] -= 1
        hand = Counter(t.tile_type for t in concealed)
        hand.update(t.tile_type for meld in melds for t in meld.tiles)
        hand[tile.tile_type] += 1
        outcomes = _ura_outcomes(pool, hand, len(state.dora_indicators)).values()
    payments = []
    for probability, ura in outcomes:
        result = evaluate_win(
            WinningHand(
                concealed_tiles=concealed,
                melds=tuple(ScoringMeld(meld.kind, meld.tiles) for meld in melds),
                winning_tile=tile,
            ),
            WinContext(
                method=WinMethod.RON,
                seat_wind=wind_for_seat(state.opponent, state.dealer_seat),
                prevailing_wind=state.prevailing_wind,
                riichi=state.context.riichi_status,
                is_ippatsu=state.context.is_ippatsu,
                situation=(
                    WinSituation.HOUTEI
                    if state.is_last_discard
                    else WinSituation.NORMAL
                ),
                dora_indicators=state.dora_indicators,
                ura_dora=UraDoraIndicators(ura),
            ),
        )
        if result.status is EvaluationStatus.NOT_COMPLETE:
            raise ValueError("structural wait and scoring completion disagree")
        if result.status is EvaluationStatus.NO_YAKU:
            return None
        payments.append((probability, result.score.ron_payment))
    return payments


def deal_in_truth(state: DealInFullState) -> DealInTruth:
    """完全情報から、相手1人の聴牌・ロンできる牌・待ち形・点数帯を返す。"""
    if not isinstance(state, DealInFullState):
        raise TypeError("state must be a DealInFullState")
    require_scoring_backend()
    seat = int(state.opponent)

    # 相手の手牌と公開された牌だけを引いた残り。1枚も残らない牌は切ることができない。
    unseen = _full_inventory()
    for river in state.rivers:
        _subtract(unseen, river)
    for meld in (meld for melds in state.melds for meld in melds):
        # 鳴いた牌は河で数えているので、手から出した牌だけを引く。
        from_hand = list(meld.tiles)
        if meld.called_tile is not None:
            from_hand.remove(meld.called_tile)
        _subtract(unseen, from_hand)
    _subtract(unseen, state.dora_indicators)
    _subtract(unseen, state.concealed[seat])
    wall = Counter(unseen)
    for other in range(4):
        if other != seat:
            _subtract(wall, state.concealed[other])

    structural = exact_hand_belief_with_waits(state.concealed[seat], state.melds[seat])
    waits = frozenset(
        tile_type_from_index(index)
        for index, raw in enumerate(structural.wait_probability_raw)
        if raw
    )
    if state.context.riichi_status is not RiichiStatus.NONE and not waits:
        raise ValueError("a riichi player must be tenpai")
    furiten = state.context.missed_ron_state is not MissedRonState.NONE or bool(
        waits & {tile.tile_type for tile in state.rivers[seat]}
    )

    is_dealer = state.opponent == state.dealer_seat
    rows = []
    for tile in DEAL_IN_TILES:
        available = unseen[tile] > 0
        payments = None
        if available and not furiten and tile.tile_type in waits:
            payments = _ron_payments(state, tile, wall)
        if payments is None:
            rows.append(TileDealInTruth(tile, available, None, None, None))
            continue
        bands = [Fraction(0)] * BAND_COUNT
        band_points = [Fraction(0)] * BAND_COUNT
        for probability, points in payments:
            band = point_band(points, is_dealer=is_dealer) - 1
            bands[band] += probability
            band_points[band] += probability * points
        rows.append(
            TileDealInTruth(
                tile=tile,
                available=True,
                shape=classify_deal_in_shape(structural, tile.tile_type),
                bands=tuple(bands),
                expected_points=sum(band_points),
                band_points=tuple(band_points),
            )
        )
    return DealInTruth(
        tenpai=bool(waits),
        structural_waits=waits,
        furiten=furiten,
        rows=tuple(rows),
    )


__all__ = [
    "DEAL_IN_CONTEXT_PROTOCOL",
    "DealInFullState",
    "DealInTruth",
    "TileDealInTruth",
    "classify_deal_in_shape",
    "deal_in_truth",
]
