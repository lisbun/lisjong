"""放銃率の待ち形・点数帯の定義と、相手1人分の出力の型。

相手の実手牌を扱わない。値の意味は`docs/deal-in-probability.md`を参照する。
"""

import math
from dataclasses import dataclass
from enum import Enum, IntEnum

from lisjong.policy_contract.seat import Seat
from lisjong.policy_contract.tile import Tile, TileCategory, TileType

DEAL_IN_DEFINITION = "deal-in-next-discard-v1"
"""聴牌・待ち形5分類・点数帯7分類・ロン合法条件の版。意味を変える時は新しい版にする。"""

BAND_COUNT = 7
_TOLERANCE = 1e-9
_CHILD_BAND_LOWER_BOUNDS = (1000, 2000, 3900, 5200, 7700, 12000, 16000)
_DEALER_BAND_LOWER_BOUNDS = (1500, 2900, 3900, 5800, 7700, 11600, 18000)


class DealInShape(IntEnum):
    """放銃専用の待ち形。複数に当てはまる牌は番号の小さい形を1つだけ選ぶ。

    構造的な待ちの確率（`HandBelief`の7形）とは意味が違い、相互に変換しない。
    """

    SEQUENCE_HIGH = 1
    SEQUENCE_LOW = 2
    KANCHAN = 3
    SHANPON = 4
    OTHER = 5


def _deal_in_tiles() -> tuple[Tile, ...]:
    tiles = []
    for category, ranks in (
        (TileCategory.MANZU, 9),
        (TileCategory.PINZU, 9),
        (TileCategory.SOUZU, 9),
        (TileCategory.HONOR, 7),
    ):
        for rank in range(1, ranks + 1):
            tiles.append(Tile(TileType(category, rank)))
            if rank == 5 and category is not TileCategory.HONOR:
                tiles.append(Tile(TileType(category, rank), is_red=True))
    return tuple(tiles)


DEAL_IN_TILES = _deal_in_tiles()
"""34牌種と赤5の37行。赤5は同じ色の通常5の直後に置く。"""


def band_lower_bounds(is_dealer: bool) -> tuple[int, ...]:
    """相手が親か子かに応じた、点数帯1〜7の下限（本場・供託を含まないロン点）。"""
    if type(is_dealer) is not bool:
        raise TypeError("is_dealer must be a bool")
    return _DEALER_BAND_LOWER_BOUNDS if is_dealer else _CHILD_BAND_LOWER_BOUNDS


def point_band(points: int, *, is_dealer: bool) -> int:
    """ロン点の点数帯の番号（1〜7）を返す。"""
    if type(points) is not int:
        raise TypeError("points must be an int")
    bounds = band_lower_bounds(is_dealer)
    if points < bounds[0]:
        raise ValueError("points are below the minimum ron payment")
    return sum(points >= lower for lower in bounds)


class CandidateKind(Enum):
    DISCARD = "discard"
    KAKAN = "kakan"


@dataclass(frozen=True, slots=True)
class DealInCandidate:
    """調べる行動1つ。打牌と加槓を区別する。"""

    kind: CandidateKind
    tile: Tile

    def __post_init__(self) -> None:
        if not isinstance(self.kind, CandidateKind):
            raise TypeError("kind must be a CandidateKind")
        if not isinstance(self.tile, Tile):
            raise TypeError("tile must be a Tile")


class DealInStatus(Enum):
    """確率を提供しているか。提供していない状態を0%として扱わない。"""

    PROVIDED = "provided"
    NOT_PROVIDED = "not_provided"  # 層の精度が基準に届かない、またはモデルがない
    UNDETERMINED = "undetermined"  # 情報の欠落・未知の形式
    CHANKAN_UNSUPPORTED = "chankan_unsupported"  # 加槓。打牌の確率で代用しない
    TILE_UNAVAILABLE = "tile_unavailable"  # その牌は全て見えていて、手牌にもない


class ZeroReason(Enum):
    """放銃率が0である理由。"""

    OWN_DISCARD = "own_discard"  # 相手の河にある
    PASSED_AFTER_RIICHI = "passed_after_riichi"  # 立直の宣言牌より後に通った
    PASSED_SINCE_LAST_DISCARD = (
        "passed_since_last_discard"  # 相手の最後の打牌より後に通った
    )
    NO_POSSIBLE_SHAPE = (
        "no_possible_shape"  # 残り枚数と両面の振聴から、全ての待ち形があり得ない
    )
    OPENING_HAND_UNCHANGED = "opening_hand_unchanged"  # 配牌から手が変わっていない

    @property
    def is_certain(self) -> bool:
        """ルールまたは枚数から確実か。配牌のままの0は近似なので含めない。"""
        return self is not ZeroReason.OPENING_HAND_UNCHANGED


def _check_probabilities(values: object, count: int, name: str) -> tuple[float, ...]:
    values = tuple(values)
    if len(values) != count:
        raise ValueError(f"{name} must have {count} values")
    if any(type(value) is not float for value in values):
        raise TypeError(f"{name} must contain only float values")
    if any(not 0.0 <= value <= 1.0 + _TOLERANCE for value in values):
        raise ValueError(f"{name} must be finite probabilities")
    return values


@dataclass(frozen=True, slots=True)
class DealInProbabilities:
    """牌1種の放銃率と内訳。聴牌確率を掛けた後の同時確率である。

    `shapes`は`DealInShape`の1〜5、`bands`は点数帯1〜7の順。どちらの合計も放銃率に
    一致する。`expected_points`は期待失点（本場・供託を含まない）。
    """

    shapes: tuple[float, ...]
    bands: tuple[float, ...]
    expected_points: float

    def __post_init__(self) -> None:
        shapes = _check_probabilities(self.shapes, len(DealInShape), "shapes")
        bands = _check_probabilities(self.bands, BAND_COUNT, "bands")
        if abs(math.fsum(shapes) - math.fsum(bands)) > _TOLERANCE:
            raise ValueError("shapes and bands must have the same total")
        if math.fsum(shapes) > 1.0 + _TOLERANCE:
            raise ValueError("the deal-in probability must not exceed 1")
        if type(self.expected_points) is not float:
            raise TypeError("expected_points must be a float")
        if not math.isfinite(self.expected_points) or self.expected_points < 0.0:
            raise ValueError("expected_points must be finite and non-negative")
        if (self.expected_points == 0.0) != (math.fsum(shapes) == 0.0):
            raise ValueError("expected_points must be zero exactly when deal-in is")
        object.__setattr__(self, "shapes", shapes)
        object.__setattr__(self, "bands", bands)

    @property
    def deal_in(self) -> float:
        return math.fsum(self.shapes)


ZERO_PROBABILITIES = DealInProbabilities((0.0,) * 5, (0.0,) * BAND_COUNT, 0.0)


@dataclass(frozen=True, slots=True)
class CandidateDealIn:
    """候補1つの結果。`probabilities`は`status`が`PROVIDED`の時だけ存在する。"""

    candidate: DealInCandidate
    status: DealInStatus
    probabilities: DealInProbabilities | None = None
    zero_reason: ZeroReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, DealInCandidate):
            raise TypeError("candidate must be a DealInCandidate")
        if not isinstance(self.status, DealInStatus):
            raise TypeError("status must be a DealInStatus")
        is_kakan = self.candidate.kind is CandidateKind.KAKAN
        if is_kakan != (self.status is DealInStatus.CHANKAN_UNSUPPORTED):
            raise ValueError("a kakan candidate must be reported as unsupported")
        if (self.status is DealInStatus.PROVIDED) != isinstance(
            self.probabilities, DealInProbabilities
        ):
            raise ValueError("probabilities must exist exactly when provided")
        if self.zero_reason is not None:
            if not isinstance(self.zero_reason, ZeroReason):
                raise TypeError("zero_reason must be a ZeroReason or None")
            if self.probabilities is None or self.probabilities.deal_in != 0.0:
                raise ValueError("zero_reason requires a zero probability")


@dataclass(frozen=True, slots=True)
class OpponentDealIn:
    """相手1人分の出力。複数の相手の合計を「誰かに放銃する率」として扱わない。

    `status`は相手全体の提供状態。未提供・判定不能でも、確実に0と分かる牌の行だけは
    値を持つ。`reason`は提供できない理由で、提供時は空文字列とする。
    `breakdown_provided`は、待ち形別・点数帯別の内訳も判定の基準を満たしたか。
    Falseなら、表示側は内訳を未提供とし、放銃率と期待失点だけを使う。
    """

    decision_id: str
    opponent: Seat
    model_identity: str | None
    status: DealInStatus
    reason: str
    tenpai: float | None
    candidates: tuple[CandidateDealIn, ...]
    definition: str = DEAL_IN_DEFINITION
    breakdown_provided: bool = False

    def __post_init__(self) -> None:
        if type(self.breakdown_provided) is not bool:
            raise TypeError("breakdown_provided must be a bool")
        if self.breakdown_provided and self.status is not DealInStatus.PROVIDED:
            raise ValueError("a breakdown needs a provided opponent")
        if not isinstance(self.decision_id, str) or not self.decision_id:
            raise ValueError("decision_id must be a non-empty str")
        if not isinstance(self.opponent, Seat):
            raise TypeError("opponent must be a Seat")
        if self.definition != DEAL_IN_DEFINITION:
            raise ValueError("unknown deal-in definition")
        if self.status not in (
            DealInStatus.PROVIDED,
            DealInStatus.NOT_PROVIDED,
            DealInStatus.UNDETERMINED,
        ):
            raise ValueError("status is not an opponent-level status")
        provided = self.status is DealInStatus.PROVIDED
        if not isinstance(self.reason, str) or provided == bool(self.reason):
            raise ValueError("reason must be given exactly when not provided")
        if self.model_identity is not None and (
            not isinstance(self.model_identity, str) or not self.model_identity
        ):
            raise ValueError("model_identity must be a non-empty str or None")
        if provided:
            _check_probabilities((self.tenpai,), 1, "tenpai")
        elif self.tenpai is not None:
            raise ValueError("tenpai must be None when not provided")
        candidates = tuple(self.candidates)
        if any(not isinstance(row, CandidateDealIn) for row in candidates):
            raise TypeError("candidates must contain only CandidateDealIn")
        if len({row.candidate for row in candidates}) != len(candidates):
            raise ValueError("candidates must be unique")
        shapes_by_type: dict[TileType, tuple[float, ...]] = {}
        for row in candidates:
            if row.status in (DealInStatus.NOT_PROVIDED, DealInStatus.UNDETERMINED):
                if row.status is not self.status:
                    raise ValueError("candidate status contradicts the opponent")
            if row.probabilities is None:
                continue
            if provided:
                if row.probabilities.deal_in > self.tenpai + _TOLERANCE:
                    raise ValueError("deal-in must not exceed the tenpai probability")
            elif row.zero_reason is None:
                raise ValueError("only known zeros are allowed when not provided")
            shapes = shapes_by_type.setdefault(
                row.candidate.tile.tile_type, row.probabilities.shapes
            )
            if shapes != row.probabilities.shapes:
                raise ValueError("red and plain fives must share shape probabilities")
        object.__setattr__(self, "candidates", candidates)


__all__ = [
    "BAND_COUNT",
    "DEAL_IN_DEFINITION",
    "DEAL_IN_TILES",
    "ZERO_PROBABILITIES",
    "CandidateDealIn",
    "CandidateKind",
    "DealInCandidate",
    "DealInProbabilities",
    "DealInShape",
    "DealInStatus",
    "OpponentDealIn",
    "ZeroReason",
    "band_lower_bounds",
    "point_band",
]
