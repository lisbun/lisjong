"""非公開手牌belief・公開済み牌provenanceのcanonical representation package。

Issue #59「風別の非公開手牌beliefを固定小数点canonical representationと
して導入する」で、非公開手牌の推定値（`HandBelief`の`expected_count` /
`red_five_probability`）を扱うcanonical representationを導入した。
Issue #61「公開済み牌情報を34牌種canonical provenance featureとして導出する」
で、既存semantic state（discard / meld / dora indicator）から導出する
exact observed integer count（`PublicTileProvenance`）を追加した。
Issue #63「観測済みprovenanceから牌保存則を検証しremaining tile inventoryを
導出する」で、self concealed handと#61 provenanceを合算したexact accounted
countをstandard physical tile inventory（`tile_inventory.py`）から差し引き、
牌保存則をfail-closedに検証しながらWind axisを持たないremaining tile
inventory（`TileConservationResult`）を導出する処理を追加した。
Issue #65「remaining tile inventoryから条件付き一様baseline HandBeliefを
導出する」で、`estimate_conditional_uniform_hand_belief()`が
`derive_remaining_tile_inventory()`の結果を、AIから区別できないremaining
hidden slots（他家concealed hand・live wall・dead wall等）へ一様かつ
exchangeableに配置されていると仮定して他家`HandBelief`へ配分する、
lisjong初のbaseline estimatorを追加した。selfは`exact_self_belief()`の
exact beliefのままとし、baseline推定の対象にしない。
Issue #68でphysical tile poolごとのglobal conservation-preserving allocationを
追加し、Issue #67でremaining inventoryから3 opponentsのbeliefをstrictに
差し引く`NonPlayerHiddenBelief`とglobal conservation validationを追加した。
Issue #82「HandBeliefに34牌種canonical axisのwait beliefを追加する」で、
`HandBelief`へstructural completion waitのcanonical representation
（`wait_probability`と、tanki / shanpon / kanchan / penchan /
ryanmen low-side / ryanmen high-side / kokushiのwait mechanism table群）を
optional featureとして追加した。wait beliefを推定するestimator、完全情報から
wait ground truthを生成するbuilder、Policyからの利用はscope外であり、
`estimate_conditional_uniform_hand_belief()` / `exact_self_belief()`等の
既存estimatorはwait beliefを未提供（`None`）のままとする。
Issue #84「完全情報手牌からcanonical structural wait ground truthを導出する」
で、完全情報のconcealed tiles + own melds（chi / pon / open kan / added kan /
concealed kanを含む既存`PublicMeld`）から、決定論的にLevel 2 exact
`HandBelief`を生成する`exact_hand_belief_with_waits()`を追加した。tile
marginals（`expected_count` / `red_five_probability`）はconcealed handのみの
既存contractを維持し、wait / wait mechanismだけがconcealed hand + own melds
を条件としたderived hand-state beliefである。hidden handからのwait推定
heuristic、learned estimator、training dataset生成、Policyへの統合はこの
builderの責務ではない。
Issue #221で、有効牌等の牌種集合をcanonical index tupleで表し、確定枚数・
fixed-point期待枚数の34牌種配列へmask適用・合計する共通処理
（`tile_type_set.py`）を追加した。

Issue #245（待ち確率の推定）で、待ち形の成立可能性を枚数制約と河との関係に分けて導出する
`wait_shape_support`（Championの古典的危険度scoreから切り出した形判定）を追加した。
推定器・評価は`lisjong.learning.riichi_wait_estimator` / `riichi_wait_evaluation`にあり、
このpackageのestimatorは待ちを未提供のままとする。

Issue #262の段階Aで、`HandBelief`に`ron_legal_probability`を追加した。
通常打牌の反実仮想contextでのロン合法確率であり、構造的待ち、実際のロン
選択、放銃確率を区別する。primary waitの提供を必要とし、rawでron<=waitを
検証する。形別groupとは独立のoptional tableで、`None`と全0を区別する。
正解計算・推定器は未提供で、既存builder/estimatorはronを`None`のまま返す。

`HandBelief`はbelief（推定値）、`PublicTileProvenance` /
`TileConservationResult`はprovenance / conservation結果（実際に観測された
exact count）であり、同じ34牌種 / red-five axisを共有するがsemanticは
異なる。`estimate_conditional_uniform_hand_belief()`は#59 / #61 / #63の
exact informationだけを条件として使うconditional uniform baselineであり、
河・副露・立直・手出しツモ切り・巡目・筋・壁・人読み等を使う追加推論、
学習済みestimator、Policyへの統合はこのpackageの責務ではない。

`lisjong.policy_contract`の`Tile` / `TileType` / `TileCategory` / `Seat` /
`Wind` / `OwnHandState` / `PolicyInput`等を再利用し、RiichiEnv、RiichiLab、
mjai、WebSocket等の外部library固有型へは依存しない。
"""

from lisjong.belief.canonical_axes import (
    concealed_hand_offset,
    red_five_index,
    red_five_offset,
    seat_for_wind,
    tile_type_from_index,
    tile_type_index,
    wind_for_seat,
    wind_from_index,
    wind_index,
)
from lisjong.belief.concealed_hand_belief import ConcealedHandBelief
from lisjong.belief.conditional_uniform_hand_belief import (
    estimate_conditional_uniform_hand_belief,
)
from lisjong.belief.fixed_point import (
    EXPECTED_COUNT_MAX_RAW,
    PROBABILITY_MAX_RAW,
    RED_FIVE_PROBABILITY_MAX_RAW,
    SCALE,
    expected_count_to_raw,
    probability_to_raw,
    raw_to_semantic,
    red_five_probability_to_raw,
    round_half_to_even_ratio,
)
from lisjong.belief.hand_belief import HandBelief
from lisjong.belief.non_player_hidden_belief import (
    NonPlayerHiddenBelief,
    derive_non_player_hidden_belief,
)
from lisjong.belief.public_provenance import (
    BASE_TILE_COUNT_MAX,
    RED_FIVE_COUNT_MAX,
    PublicTileProvenance,
    TileProvenanceCounts,
    WindTileProvenanceCounts,
    encode_public_tile_provenance,
)
from lisjong.belief.self_belief import exact_self_belief
from lisjong.belief.tile_conservation import (
    TileConservationResult,
    derive_remaining_tile_inventory,
)
from lisjong.belief.tile_inventory import (
    RED_FIVE_AXIS_COUNT,
    STANDARD_RED_FIVE_COUNTS,
    STANDARD_TILE_COUNTS,
    TILE_TYPE_COUNT,
    TOTAL_PHYSICAL_TILE_COUNT,
)
from lisjong.belief.tile_type_set import (
    intersect_tile_type_sets,
    mask_tile_type_values,
    sum_tile_type_values,
    tile_type_set,
)

_LAZY_GROUND_TRUTH_NAMES = frozenset(
    {
        "exact_hand_belief_with_waits",
        "exact_hand_belief_with_waits_for_own_hand_state",
    }
)


def __getattr__(name: str) -> object:
    """正解builderの再exportを、参照された時だけ読み込む。

    `canonical_axes`等を使うだけの推論moduleが、このpackageを経由して正解moduleを
    読み込まないようにする（Project ADR 0014）。既存の参照方法は変わらない。
    """
    if name in _LAZY_GROUND_TRUTH_NAMES:
        from lisjong.belief import exact_wait_ground_truth

        return getattr(exact_wait_ground_truth, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BASE_TILE_COUNT_MAX",
    "EXPECTED_COUNT_MAX_RAW",
    "PROBABILITY_MAX_RAW",
    "RED_FIVE_AXIS_COUNT",
    "RED_FIVE_COUNT_MAX",
    "RED_FIVE_PROBABILITY_MAX_RAW",
    "SCALE",
    "STANDARD_RED_FIVE_COUNTS",
    "STANDARD_TILE_COUNTS",
    "TILE_TYPE_COUNT",
    "TOTAL_PHYSICAL_TILE_COUNT",
    "ConcealedHandBelief",
    "HandBelief",
    "NonPlayerHiddenBelief",
    "PublicTileProvenance",
    "TileConservationResult",
    "TileProvenanceCounts",
    "WindTileProvenanceCounts",
    "concealed_hand_offset",
    "derive_remaining_tile_inventory",
    "derive_non_player_hidden_belief",
    "encode_public_tile_provenance",
    "estimate_conditional_uniform_hand_belief",
    "exact_hand_belief_with_waits",
    "exact_hand_belief_with_waits_for_own_hand_state",
    "exact_self_belief",
    "expected_count_to_raw",
    "intersect_tile_type_sets",
    "mask_tile_type_values",
    "probability_to_raw",
    "raw_to_semantic",
    "red_five_index",
    "red_five_offset",
    "red_five_probability_to_raw",
    "round_half_to_even_ratio",
    "seat_for_wind",
    "sum_tile_type_values",
    "tile_type_from_index",
    "tile_type_index",
    "tile_type_set",
    "wind_for_seat",
    "wind_from_index",
    "wind_index",
]
