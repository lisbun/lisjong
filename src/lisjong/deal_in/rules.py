"""公開情報だけによる放銃率の規則と、モデルの予測から出力への組立て。

入力は判断者から見える`PolicyInput`と公開行動の集計だけで、相手の実手牌を渡す引数を
持たない。`truth`と既存の正解moduleは、間接的にも読み込まない。
"""

import math
from collections.abc import Container, Iterable, Sequence
from dataclasses import dataclass

from lisjong.belief.canonical_axes import red_five_index, tile_type_index
from lisjong.belief.opponent_activity import Activity
from lisjong.belief.riichi_safe_tiles import derive_riichi_safe_tiles
from lisjong.belief.tile_conservation import (
    TileConservationResult,
    derive_remaining_tile_inventory,
)
from lisjong.belief.wait_shape_support import wait_shape_support
from lisjong.deal_in.estimate import (
    BAND_COUNT,
    DEAL_IN_TILES,
    ZERO_PROBABILITIES,
    CandidateDealIn,
    CandidateKind,
    DealInCandidate,
    DealInProbabilities,
    DealInShape,
    DealInStatus,
    OpponentDealIn,
    ZeroReason,
    band_lower_bounds,
)
from lisjong.policy_contract.meld import MeldKind
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.seat import Seat
from lisjong.policy_contract.tile import TileCategory, TileType

_SHAPE_COUNT = len(DealInShape)
_INPUT_TOLERANCE = 1e-6
_LIVE_WALL_SIZE = 70
_TILE_INDEX = {tile: index for index, tile in enumerate(DEAL_IN_TILES)}
_ORPHANS = tuple(
    TileType(category, rank)
    for category in (TileCategory.MANZU, TileCategory.PINZU, TileCategory.SOUZU)
    for rank in (1, 9)
) + tuple(TileType(TileCategory.HONOR, rank) for rank in range(1, 8))


def _distribution(values: Sequence[float], count: int, name: str) -> tuple[float, ...]:
    values = tuple(values)
    if len(values) != count or any(type(value) is not float for value in values):
        raise ValueError(f"{name} must have {count} float values")
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(f"{name} must be finite and non-negative")
    total = math.fsum(values)
    if abs(total - 1.0) > _INPUT_TOLERANCE:
        raise ValueError(f"{name} must sum to 1")
    return tuple(value / total for value in values)


@dataclass(frozen=True, slots=True)
class DealInPrediction:
    """モデルの3つの予測。牌の並びは34牌種、点数帯だけ`DEAL_IN_TILES`の37行。

    - `tenpai`: 聴牌確率
    - `shapes[牌種]`: 聴牌時の（ロン不可, 待ち形1〜5）。合計1
    - `bands[行][待ち形]`: その待ち形でロン可能な時の点数帯1〜7。合計1
    - `band_mean_points`: 点数帯ごとの平均点。帯の範囲内の値
    """

    model_identity: str
    tenpai: float
    shapes: tuple[tuple[float, ...], ...]
    bands: tuple[tuple[tuple[float, ...], ...], ...]
    band_mean_points: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.model_identity, str) or not self.model_identity:
            raise ValueError("model_identity must be a non-empty str")
        if type(self.tenpai) is not float or not 0.0 <= self.tenpai <= 1.0:
            raise ValueError("tenpai must be a float probability")
        if len(self.shapes) != 34 or len(self.bands) != len(DEAL_IN_TILES):
            raise ValueError("shapes must have 34 rows and bands must have 37 rows")
        if any(len(row) != _SHAPE_COUNT for row in self.bands):
            raise ValueError("bands must have one distribution for each shape")
        means = tuple(self.band_mean_points)
        if len(means) != BAND_COUNT or any(
            type(mean) is not float or not math.isfinite(mean) for mean in means
        ):
            raise ValueError("band_mean_points must have 7 finite float values")
        object.__setattr__(
            self,
            "shapes",
            tuple(
                _distribution(row, _SHAPE_COUNT + 1, "shapes") for row in self.shapes
            ),
        )
        object.__setattr__(
            self,
            "bands",
            tuple(
                tuple(_distribution(cell, BAND_COUNT, "bands") for cell in row)
                for row in self.bands
            ),
        )
        object.__setattr__(self, "band_mean_points", means)


@dataclass(frozen=True, slots=True)
class PredictionUnavailable:
    """予測を出せないこと。未提供と判定不能を区別し、理由を必ず付ける。"""

    status: DealInStatus
    reason: str

    def __post_init__(self) -> None:
        if self.status not in (DealInStatus.NOT_PROVIDED, DealInStatus.UNDETERMINED):
            raise ValueError("status must be NOT_PROVIDED or UNDETERMINED")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("reason must be a non-empty str")


def opening_hand_unchanged(
    policy_input: PolicyInput, opponent: Seat, activity: Activity
) -> bool:
    """相手の手が配牌のままか（局の最初から全てツモ切り、または未打牌か）。

    行動の事実だけを使い、回線落ちの推定（`status`）は使わない。
    公開状態と食い違う集計は、古い・別の局のものとして拒否する。
    """
    if not isinstance(activity, Activity):
        raise TypeError("activity must be an Activity")
    if activity.opponent != opponent:
        raise ValueError("activity belongs to another opponent")
    not_acted = (
        activity.opportunities == 0
        and activity.forced == 0
        and activity.gaps == 0
        and activity.last_active is None
    )
    if not activity.all_from_start and not not_acted:
        return False
    player = policy_input.players[int(opponent)]
    if (
        activity.opportunities != len(player.discards)
        or player.melds
        or player.riichi is not RiichiState.NONE
        or any(not discard.tsumogiri for discard in player.discards)
    ):
        raise ValueError("activity contradicts the public state")
    return True


def remaining_draws(policy_input: PolicyInput) -> int:
    """自席の打牌判断の時点で、あと何枚ツモれるか（嶺上ツモも1枚と数える）。0なら河底。

    `live_wall_tiles_remaining`は作る側によって起点が70と84に分かれるため使わず、
    公開された打牌と副露から数える。これから切る1枚を含む打牌の数から、ツモらずに
    切ったチー・ポンを引き、切らずにツモった暗槓を足すとツモの数になる。大明槓は
    嶺上ツモと打牌が1つずつ、加槓は元のポンと嶺上ツモが打ち消し合うので影響しない。
    """
    draws = 1
    for player in policy_input.players:
        draws += len(player.discards)
        for meld in player.melds:
            if meld.kind in (MeldKind.CHI, MeldKind.PON):
                draws -= 1
            elif meld.kind is MeldKind.ANKAN:
                draws += 1
    if not 0 < draws <= _LIVE_WALL_SIZE:
        raise ValueError("public discards and melds do not match a discard decision")
    return _LIVE_WALL_SIZE - draws


def certain_ron_illegal_tile_types(
    policy_input: PolicyInput, opponent: Seat, *, history_complete: bool
) -> dict[TileType, ZeroReason]:
    """ルール上ロンされない牌種と根拠。

    - 相手の河にある牌
    - 立直者: 宣言牌より後に通った牌
    - 立直していない相手: その相手の最後の打牌より後に他家が切って通った牌。手牌は
      その時から変わっていないので、ロンできたなら同巡の振聴、役がなかったなら今も
      役がない。河底の役が新しく付く最後の打牌だけは除く。

    3つ目は、打牌が1つ欠けただけで誤った0になる。`history_complete`は打牌と副露の
    記録に欠落がないことを呼び出し側が示す値で、Falseなら3つ目を使わない。
    """
    zeros = {
        discard.tile.tile_type: ZeroReason.OWN_DISCARD
        for discard in policy_input.players[int(opponent)].discards
    }
    for player in derive_riichi_safe_tiles(policy_input).by_riichi_player:
        if player.riichi_seat == opponent:
            for tile_type in player.passed_tile_types:
                zeros.setdefault(tile_type, ZeroReason.PASSED_AFTER_RIICHI)
    target = policy_input.players[int(opponent)]
    if (
        history_complete
        and target.riichi is RiichiState.NONE
        and remaining_draws(policy_input) > 0
    ):
        last = max((discard.order for discard in target.discards), default=-1)
        for player in policy_input.players:
            for discard in player.discards:
                if discard.order > last:
                    zeros.setdefault(
                        discard.tile.tile_type, ZeroReason.PASSED_SINCE_LAST_DISCARD
                    )
    return zeros


def possible_shapes(
    tile_type: TileType,
    remaining_tile_counts: Sequence[int],
    *,
    has_melds: bool,
    zeros: Container[TileType],
) -> tuple[bool, ...]:
    """待ち形1〜5で、ロンされることがあり得るか。

    判断者から見た残り枚数と、両面の反対側の牌の振聴で決める。両面は必ず両側の牌を
    待つので、反対側が確実にロンされない牌（`zeros`、`certain_ron_illegal_tile_types`
    の結果）なら、こちら側もロンされない。例: 6mが相手の河にあれば、78mの9mは0。
    辺張・嵌張・双ポン・単騎は残る。
    """
    support = wait_shape_support(tile_type, remaining_tile_counts)

    def ryanmen_furiten(step: int) -> bool:
        other = tile_type.rank + step
        return 1 <= other <= 9 and TileType(tile_type.category, other) in zeros

    kokushi = False
    if not has_melds and tile_type in _ORPHANS:
        # 国士無双の聴牌は、待ち牌以外の12種を持ち、13枚目は幺九牌のどれか。
        others = [
            remaining_tile_counts[tile_type_index(orphan)]
            for orphan in _ORPHANS
            if orphan != tile_type
        ]
        own = remaining_tile_counts[tile_type_index(tile_type)]
        kokushi = min(others) >= 1 and (own >= 1 or max(others) >= 2)
    return (
        (support.ryanmen_high_side and not ryanmen_furiten(-3))
        or (support.penchan and tile_type.rank == 3),
        (support.ryanmen_low_side and not ryanmen_furiten(3))
        or (support.penchan and tile_type.rank == 7),
        support.kanchan,
        support.shanpon,
        support.tanki or kokushi,
    )


def _is_available(
    policy_input: PolicyInput,
    inventory: TileConservationResult,
    candidate: DealInCandidate,
) -> bool:
    tile = candidate.tile
    if tile in policy_input.own_hand.concealed_tiles:
        return True
    remaining = inventory.remaining_tile_counts[tile_type_index(tile.tile_type)]
    if tile.tile_type.category is TileCategory.HONOR or tile.tile_type.rank != 5:
        return remaining > 0
    red = inventory.remaining_red_five_counts[red_five_index(tile.tile_type.category)]
    return red > 0 if tile.is_red else remaining - red > 0


def estimate_opponent_deal_in(
    policy_input: PolicyInput,
    opponent: Seat,
    activity: Activity,
    candidates: Iterable[DealInCandidate],
    prediction: DealInPrediction | PredictionUnavailable,
    *,
    decision_id: str,
) -> OpponentDealIn:
    """自席の打牌判断での、相手1人への放銃率を組み立てる。

    確率は 聴牌確率 × 待ち形の確率 × 点数帯の確率 で作る。立直成立者の聴牌確率は1に
    固定する。確実に0の牌・成立しない待ち形は0にし、減らした分を他へ配分しない。
    判定不能は「配牌のまま」の0より優先し、0%に置き換えない。
    """
    if not isinstance(policy_input, PolicyInput):
        raise TypeError("policy_input must be a PolicyInput")
    if not isinstance(opponent, Seat):
        raise TypeError("opponent must be a Seat")
    if opponent == policy_input.self_seat:
        raise ValueError("opponent must not be the deciding seat")
    if not isinstance(prediction, (DealInPrediction, PredictionUnavailable)):
        raise TypeError("prediction must be a prediction or PredictionUnavailable")
    candidates = tuple(candidates)
    if any(not isinstance(candidate, DealInCandidate) for candidate in candidates):
        raise TypeError("candidates must contain only DealInCandidate")

    player = policy_input.players[int(opponent)]
    undetermined = (
        isinstance(prediction, PredictionUnavailable)
        and prediction.status is DealInStatus.UNDETERMINED
    )
    unchanged = (
        opening_hand_unchanged(policy_input, opponent, activity) and not undetermined
    )
    zeros = certain_ron_illegal_tile_types(
        policy_input,
        opponent,
        history_complete=activity.gaps == 0 and not undetermined,
    )
    inventory = derive_remaining_tile_inventory(policy_input)
    has_melds = bool(player.melds)

    model_identity = None
    tenpai = None
    reason = ""
    if unchanged:
        status, tenpai = DealInStatus.PROVIDED, 0.0
    elif isinstance(prediction, PredictionUnavailable):
        status, reason = prediction.status, prediction.reason
    else:
        status, model_identity = DealInStatus.PROVIDED, prediction.model_identity
        accepted = player.riichi is RiichiState.ACCEPTED
        tenpai = 1.0 if accepted else prediction.tenpai
        bounds = band_lower_bounds(opponent == policy_input.round.dealer_seat)
        for mean, lower, upper in zip(
            prediction.band_mean_points,
            bounds,
            bounds[1:] + (math.inf,),
            strict=True,
        ):
            if not lower <= mean < upper:
                raise ValueError("band_mean_points must lie inside each point band")

    def row(candidate: DealInCandidate) -> CandidateDealIn:
        if candidate.kind is CandidateKind.KAKAN:
            return CandidateDealIn(candidate, DealInStatus.CHANKAN_UNSUPPORTED)
        if not _is_available(policy_input, inventory, candidate):
            return CandidateDealIn(candidate, DealInStatus.TILE_UNAVAILABLE)
        tile_type = candidate.tile.tile_type
        possible = possible_shapes(
            tile_type,
            inventory.remaining_tile_counts,
            has_melds=has_melds,
            zeros=zeros,
        )
        zero = zeros.get(tile_type)
        if zero is None and not any(possible):
            zero = ZeroReason.NO_POSSIBLE_SHAPE
        if zero is None and unchanged:
            zero = ZeroReason.OPENING_HAND_UNCHANGED
        if zero is not None:
            return CandidateDealIn(
                candidate, DealInStatus.PROVIDED, ZERO_PROBABILITIES, zero
            )
        if status is not DealInStatus.PROVIDED:
            return CandidateDealIn(candidate, status)
        conditional = prediction.shapes[tile_type_index(tile_type)][1:]
        shapes = tuple(
            tenpai * probability if allowed else 0.0
            for probability, allowed in zip(conditional, possible, strict=True)
        )
        by_shape = prediction.bands[_TILE_INDEX[candidate.tile]]
        bands = tuple(
            math.fsum(
                shape * cell[band] for shape, cell in zip(shapes, by_shape, strict=True)
            )
            for band in range(BAND_COUNT)
        )
        expected = math.fsum(
            band * mean
            for band, mean in zip(bands, prediction.band_mean_points, strict=True)
        )
        return CandidateDealIn(
            candidate,
            DealInStatus.PROVIDED,
            DealInProbabilities(shapes, bands, expected),
        )

    return OpponentDealIn(
        decision_id=decision_id,
        opponent=opponent,
        model_identity=model_identity,
        status=status,
        reason=reason,
        tenpai=tenpai,
        candidates=tuple(row(candidate) for candidate in candidates),
    )


__all__ = [
    "DealInPrediction",
    "PredictionUnavailable",
    "certain_ron_illegal_tile_types",
    "estimate_opponent_deal_in",
    "opening_hand_unchanged",
    "possible_shapes",
    "remaining_draws",
]
