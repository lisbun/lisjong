"""他家リーチ者の構造的待ち確率の推定 v2（lisbun/lisjong#285、推論側）。

推論は`PolicyInput`と対象席だけを入力にする。対象席は、観測者以外で公開情報上リーチして
いる席に限る。それ以外の席には推定値を出さず`None`を返す（ゼロ予測にしない）。
学習・評価は`lisjong.learning.riichi_wait_v2_evaluation`が行い、正解・手牌などの
学習専用の事実はこのmoduleへ渡さない。ML runtimeには依存しない。

#245 v1（`lisjong.learning.riichi_wait_estimator`）は変更しない。v2の特徴は、v1の
特徴（`wait_features`）を対象席について同じ定義で作り、次を加えたものである
（#285の事前登録補足。新しい積の交互作用は加えない）。

- ``tedashi_last_*``: 対象席の最後の手出し（``tsumogiri=False``で``order``が最大の打牌。
  鳴かれた打牌も含む）と対象牌の関係。排他的な分類で、数牌は
  ``same`` > 同色±1 > 同色±2 > 同色±3 > 同色のその他（``same_suit_far``）> ``other``、
  字牌は``same`` / ``other``。手出しがなければ``no_tedashi``。宣言牌の復元ではない
  （ツモ切り宣言なら一致しない）
- ``tedashi_matagi`` / ``tedashi_urasuji``: 対象席の手出しの数牌（rank r）から見た、
  同色の対象牌（rank k）のまたぎ筋・裏筋
- ``dora_near_1`` / ``dora_near_2``: 実ドラ（表示牌から変換）でない数牌について、
  同色の実ドラへの最小距離が1 / 2。赤五の赤ドラは含めない（v1の``dora``はそのまま）
- ``riichi_count_{1,2,3}``: 観測者以外のリーチ者数。``observer_riichi``: 観測者がリーチ中
- ``other_riichi_river_contains``: 対象席と観測者を除くリーチ者の、現在の河の和集合に
  その牌種があるか。他家の河にある牌も対象の構造的待ちになり得るため、確率を0に
  固定しない（加法的な特徴の1つ）

赤牌は牌種（``TileType``）にfoldする。
"""

from dataclasses import dataclass
from math import exp

from lisjong.belief.canonical_axes import tile_type_from_index
from lisjong.learning.riichi_deal_in_estimator import RiichiView, seat_view
from lisjong.learning.riichi_wait_estimator import (
    BIAS,
    CLIP_EPSILON,
    clip_probability,
    wait_features,
)
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.tile import TileCategory, TileType

FEATURE_SET = "riichi-wait-features-v2"
TILE_TYPES = tuple(tile_type_from_index(index) for index in range(34))

Features = tuple[tuple[str, float], ...]


def riichi_targets(policy_input: PolicyInput) -> tuple[int, ...]:
    """観測者以外で、公開情報上リーチしている席（席順）。"""
    seat = int(policy_input.self_seat)
    return tuple(
        index
        for index, player in enumerate(policy_input.players)
        if index != seat and player.riichi is not RiichiState.NONE
    )


def _require_seat(target_seat: object) -> int:
    if type(target_seat) is not int or not 0 <= target_seat <= 3:
        raise ValueError("the target seat must be an int seat index in 0..3")
    return target_seat


@dataclass(frozen=True, slots=True)
class TargetContext:
    """1判断・1対象席について、牌に依らない公開情報の要約。"""

    view: RiichiView
    tedashi: tuple[TileType, ...]
    tedashi_last: TileType | None
    other_riichi_river: frozenset[TileType]
    riichi_count: int
    observer_riichi: bool


def target_context(policy_input: PolicyInput, target_seat: int) -> TargetContext:
    """対象席の要約。対象席がリーチ中の他家でなければ`ValueError`。"""
    target_seat = _require_seat(target_seat)
    targets = riichi_targets(policy_input)
    if target_seat not in targets:
        raise ValueError("the target seat is not a riichi opponent")
    view = seat_view(policy_input, target_seat)
    hand_cut = sorted(
        (discard.order, discard.tile.tile_type)
        for discard in policy_input.players[target_seat].discards
        if not discard.tsumogiri
    )
    observer = int(policy_input.self_seat)
    other_river = frozenset(
        discard.tile.tile_type
        for seat in targets
        if seat != target_seat
        for discard in policy_input.players[seat].discards
    )
    return TargetContext(
        view=view,
        tedashi=tuple(tile for _, tile in hand_cut),
        tedashi_last=hand_cut[-1][1] if hand_cut else None,
        other_riichi_river=other_river,
        riichi_count=len(targets),
        observer_riichi=policy_input.players[observer].riichi is not RiichiState.NONE,
    )


def _tedashi_relation(tile: TileType, last: TileType | None) -> str:
    if last is None:
        return "no_tedashi"
    if tile == last:
        return "same"
    if (
        tile.category is TileCategory.HONOR
        or last.category is TileCategory.HONOR
        or tile.category is not last.category
    ):
        return "other"
    distance = abs(tile.rank - last.rank)
    return f"adj{distance}" if distance <= 3 else "same_suit_far"


def matagi_ranks(rank: int) -> frozenset[int]:
    """手出しのrank ``r``のまたぎ筋: (r-2, r+1)と(r-1, r+2)。両端が1..9の組だけ。"""
    result: set[int] = set()
    if rank - 2 >= 1 and rank + 1 <= 9:
        result |= {rank - 2, rank + 1}
    if rank - 1 >= 1 and rank + 2 <= 9:
        result |= {rank - 1, rank + 2}
    return frozenset(result)


def urasuji_ranks(rank: int) -> frozenset[int]:
    """手出しのrank ``r``の裏筋: (r+1, r+4)と(r-4, r-1)。両端が1..9の組だけ。"""
    result: set[int] = set()
    if rank + 4 <= 9:
        result |= {rank + 1, rank + 4}
    if rank - 4 >= 1:
        result |= {rank - 4, rank - 1}
    return frozenset(result)


def wait_features_v2(context: TargetContext, tile: TileType) -> Features:
    """牌種`tile`を対象席が待つかどうかの特徴（名前と値の組、名前順）。"""
    names: list[tuple[str, float]] = list(wait_features(context.view, tile))
    added = {
        f"tedashi_last_{_tedashi_relation(tile, context.tedashi_last)}",
        f"riichi_count_{context.riichi_count}",
    }
    if context.observer_riichi:
        added.add("observer_riichi")
    if tile in context.other_riichi_river:
        added.add("other_riichi_river_contains")
    if tile.category is not TileCategory.HONOR:
        rank = tile.rank
        same_suit = [t.rank for t in context.tedashi if t.category is tile.category]
        if any(rank in matagi_ranks(r) for r in same_suit):
            added.add("tedashi_matagi")
        if any(rank in urasuji_ranks(r) for r in same_suit):
            added.add("tedashi_urasuji")
        if tile not in context.view.dora:
            distances = [
                abs(rank - dora.rank)
                for dora in context.view.dora
                if dora.category is tile.category
            ]
            nearest = min(distances, default=None)
            if nearest in (1, 2):
                added.add(f"dora_near_{nearest}")
    return tuple(sorted(names + [(name, 1.0) for name in added]))


def wait_feature_table_v2(
    policy_input: PolicyInput, target_seat: int
) -> tuple[Features, ...]:
    """1判断・1対象席について、34牌種（canonical順）それぞれの特徴を返す。

    学習・推論の両方がこの関数を使う。入力は`PolicyInput`と対象席だけ。
    """
    context = target_context(policy_input, target_seat)
    return tuple(wait_features_v2(context, tile) for tile in TILE_TYPES)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + exp(-value))
    z = exp(value)
    return z / (1.0 + z)


@dataclass(frozen=True, slots=True)
class LogisticWaitModelV2:
    """v2推定器: 特徴のlogistic回帰。河由来の特徴も確率を0に固定しない。"""

    weights: tuple[tuple[str, float], ...]
    feature_set: str = FEATURE_SET

    def __post_init__(self) -> None:
        if self.feature_set != FEATURE_SET:
            raise ValueError(f"unknown feature set {self.feature_set!r}")
        names = [name for name, _ in self.weights]
        if len(names) != len(set(names)):
            raise ValueError("duplicate feature weight")

    def predict_table(self, table: tuple[Features, ...]) -> tuple[float, ...]:
        """特徴表（34牌種）から、clipした確率をcanonical順に返す。"""
        weights = dict(self.weights)
        return tuple(
            clip_probability(
                _sigmoid(sum(weights.get(name, 0.0) * v for name, v in features))
            )
            for features in table
        )

    def predict(
        self, policy_input: PolicyInput, target_seat: int
    ) -> dict[TileType, float] | None:
        """対象席の34牌種の待ち確率。対象席がリーチ中の他家でなければ`None`。"""
        target_seat = _require_seat(target_seat)
        if target_seat not in riichi_targets(policy_input):
            return None
        table = wait_feature_table_v2(policy_input, target_seat)
        return dict(zip(TILE_TYPES, self.predict_table(table)))


__all__ = [
    "BIAS",
    "CLIP_EPSILON",
    "FEATURE_SET",
    "TILE_TYPES",
    "LogisticWaitModelV2",
    "TargetContext",
    "matagi_ranks",
    "riichi_targets",
    "target_context",
    "urasuji_ranks",
    "wait_feature_table_v2",
    "wait_features_v2",
]
