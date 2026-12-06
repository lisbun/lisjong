"""オーラスの着順変化でリーチ下の1向聴を押し引きする実験候補（#387）。

仕様は`docs/all-last-placement-riichi-response-candidate.md`。未昇格の実験候補で、
Championと#377の候補（RR）は書き換えない。exact parentはRR
（`RiichiResponsePlacementAwareSpeedCallPolicy`、`push-dora-1 / push-wall-24 /
fold-dora-1`）。

## ゲート

次をすべて満たす打牌判断だけを対象とする（点数状況modeは問わない）。

- オーラス（Championの`_is_all_last`と同じ: 南4局・西入以降）
- 他家リーチあり
- どの打牌でも聴牌にならず、打牌後の最小向聴数が1（RRと同じ）
- 現在・和了・各放銃シナリオのどれでも、自分の点数が他家の誰とも同点でない

## 点数移動のモデル（公開情報だけ）

- 和了: 自分 + G（G = V_real + 1,000 × 供託 + 300 × 本場）、他3人は不変。
  V_realは#384の`estimate_one_shanten_hand_value`の値で、自分が親なら関数内の
  子換算（×2/3）を戻す（×3/2）
- リーチ者 r への放銃: 自分 − (L + 300 × 本場)、r + (L + 300 × 本場 + 1,000 × 供託)、
  他の2人は不変

着順 = 自分より点数が厳密に高い人数 + 1 を、常に4人全員の点数で数える。

## 規則

    PUSH: rank_win < rank_now、かつ全リーチ者 r で rank_deal(r) <= rank_now
          -> 他家リーチがないものとしてChampionに選ばせる
    FOLD: rank_win = rank_now、かついずれかのリーチ者 r で rank_deal(r) > rank_now
          -> 古典的危険度score（リーチ者ごとの最大）が最小の打牌へ絞ってChampionに選ばせる

発動した規則はRRの条件（共通現物・門前・dora枚数・残り山）を意図的に上書きする。
候補が使わない規則の条件が成立した場合と、ゲート外・条件不成立・同点除外の場合は
RRと完全に同じ動作をする。和了・立直・鳴き・Passの判断、聴牌時と2向聴以上の打牌は
変えない。PolicyInput以外の状態やhidden informationは使用せず、instanceに
cross-decision stateを保持しない。
"""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from lisjong.hand_evaluation import calculate_shanten
from lisjong.policies.placement_aware_speed_call import (
    PlacementAwareSpeedCallPolicy,
    _is_all_last,
)
from lisjong.policies.riichi_response_hand_value import (
    estimate_one_shanten_hand_value,
)
from lisjong.policies.riichi_response_placement_aware_speed_call import (
    RiichiResponseParameters,
    RiichiResponsePlacementAwareSpeedCallPolicy,
    _minimum_danger_actions,
    _without_opponent_riichi,
)
from lisjong.policy_contract.action import DiscardAction
from lisjong.policy_contract.policy_decision import PolicyDecision
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.riichi import RiichiState
from lisjong.structural_efficiency import post_discard_concealed_hand

ALL_LAST_PLACEMENT_SEARCH_SPACE_VERSION = "all-last-placement-search-space-v1"
_IDENTITY_PREFIX = "riichi-response-all-last-placement-v1"

RIICHI_RESPONSE_PARENT_PARAMETERS = RiichiResponseParameters(
    push_minimum_dora=1, push_minimum_live_wall=24, fold_maximum_dora=1
)
"""exact parent RR（#377の`push-dora-1 / push-wall-24 / fold-dora-1`）。"""

_HONBA_POINTS = 300
_RIICHI_STICK_POINTS = 1000
_DEALER_REAL_FACTOR = Fraction(3, 2)


def is_all_last(policy_input: PolicyInput) -> bool:
    """候補のゲートと同じオーラス判定（Championの`_is_all_last`: 南4局・西入以降）。

    shadow測定で、候補を評価する判断の範囲をlisjongの定義のまま決めるために公開する。
    """
    if not isinstance(policy_input, PolicyInput):
        raise TypeError("policy_input must be a PolicyInput")
    return _is_all_last(policy_input)


class AllLastPlacementRules(Enum):
    """候補が使う規則。値はidentityの一部。"""

    PUSH_ONLY = "push"
    FOLD_ONLY = "fold"
    BOTH = "both"

    @property
    def push_enabled(self) -> bool:
        return self is not AllLastPlacementRules.FOLD_ONLY

    @property
    def fold_enabled(self) -> bool:
        return self is not AllLastPlacementRules.PUSH_ONLY


@dataclass(frozen=True, slots=True)
class AllLastPlacementParameters:
    """代表的な放銃失点 L と、使う規則。"""

    deal_in_points: int
    rules: AllLastPlacementRules

    def __post_init__(self) -> None:
        if type(self.deal_in_points) is not int or self.deal_in_points <= 0:
            raise ValueError("deal_in_points must be a positive int")
        if not isinstance(self.rules, AllLastPlacementRules):
            raise TypeError("rules must be an AllLastPlacementRules")

    @property
    def identity(self) -> str:
        """パラメータ値だけから決まる候補identity（class名から導出しない）。"""
        return (
            f"{_IDENTITY_PREFIX}:deal-in-{self.deal_in_points}:rules-{self.rules.value}"
        )


_SEARCH_DEAL_IN_POINTS = (3900, 8000)
_SEARCH_RULES = (
    AllLastPlacementRules.PUSH_ONLY,
    AllLastPlacementRules.FOLD_ONLY,
    AllLastPlacementRules.BOTH,
)


def all_last_placement_search_space() -> tuple[AllLastPlacementParameters, ...]:
    """探索空間v1の6候補を固定順（Lを外側、規則 push / fold / bothを内側）で返す。"""
    return tuple(
        AllLastPlacementParameters(deal_in_points=points, rules=rules)
        for points in _SEARCH_DEAL_IN_POINTS
        for rules in _SEARCH_RULES
    )


class AllLastPlacementStage(Enum):
    """1つの打牌判断がゲートのどこまで進んだか（ゲートの順）。"""

    NO_OPPONENT_RIICHI = "no-opponent-riichi"
    NOT_ALL_LAST = "not-all-last"
    NOT_ONE_SHANTEN = "not-one-shanten"
    TIE_EXCLUDED = "tie-excluded"
    NO_RULE = "no-rule"
    PUSH = "push"
    FOLD = "fold"


GATE_REACHED_STAGES = (
    AllLastPlacementStage.TIE_EXCLUDED,
    AllLastPlacementStage.NO_RULE,
    AllLastPlacementStage.PUSH,
    AllLastPlacementStage.FOLD,
)
"""オーラス・他家リーチ・1向聴のゲート（同点除外の前まで）に到達したstage。"""


@dataclass(frozen=True, slots=True)
class AllLastPlacementAnalysis:
    """1つの打牌判断の、規則の条件に関するanalysis（Lに依存し、規則の有効化には依存しない）。

    `stage`がPUSH / FOLDでも、候補がその規則を使わなければ発動しない
    （`fires`で判定する）。ゲートに到達したstageだけが着順・点数の値を持つ。
    """

    stage: AllLastPlacementStage
    hand_value: Fraction | None = None
    win_gain: Fraction | None = None
    rank_now: int | None = None
    rank_win: int | None = None
    rank_deal: tuple[tuple[int, int], ...] = ()

    @property
    def gate_reached(self) -> bool:
        return self.stage in GATE_REACHED_STAGES

    def fires(self, rules: AllLastPlacementRules) -> bool:
        """この規則の組で、新規則が発動する（RRと異なる経路をとる）か。"""
        if self.stage is AllLastPlacementStage.PUSH:
            return rules.push_enabled
        if self.stage is AllLastPlacementStage.FOLD:
            return rules.fold_enabled
        return False


def _rank(scores: tuple[Fraction, ...], seat: int) -> int:
    own = scores[seat]
    return 1 + sum(
        1 for index, score in enumerate(scores) if index != seat and score > own
    )


def _tied(scores: tuple[Fraction, ...], seat: int) -> bool:
    own = scores[seat]
    return any(score == own for index, score in enumerate(scores) if index != seat)


def placement_scenarios(
    policy_input: PolicyInput, hand_value: Fraction, deal_in_points: int
) -> tuple[
    tuple[Fraction, ...],
    tuple[Fraction, ...],
    tuple[tuple[int, tuple[Fraction, ...]], ...],
]:
    """現在・和了・リーチ者ごとの放銃シナリオの4人の点数を返す。

    `hand_value`は実点の V_real（親の子換算を戻した値）。放銃シナリオは
    リーチ中の他家の席番号の昇順で返す。
    """
    seat = int(policy_input.self_seat)
    round_state = policy_input.round
    honba = _HONBA_POINTS * round_state.honba
    sticks = _RIICHI_STICK_POINTS * round_state.riichi_sticks
    now = tuple(Fraction(player.score) for player in policy_input.players)
    win = tuple(
        score + hand_value + sticks + honba if index == seat else score
        for index, score in enumerate(now)
    )
    deals = []
    for riichi_seat, player in enumerate(policy_input.players):
        if riichi_seat == seat or player.riichi is RiichiState.NONE:
            continue
        payment = deal_in_points + honba
        deals.append(
            (
                riichi_seat,
                tuple(
                    score - payment
                    if index == seat
                    else score + payment + sticks
                    if index == riichi_seat
                    else score
                    for index, score in enumerate(now)
                ),
            )
        )
    return now, win, tuple(deals)


def analyze_all_last_placement(
    policy_input: PolicyInput,
    discard_actions: tuple[DiscardAction, ...],
    deal_in_points: int,
) -> AllLastPlacementAnalysis:
    """候補の`_decide_discard`と同じ入力で、ゲートと規則の条件を判定する。"""
    if not isinstance(policy_input, PolicyInput):
        raise TypeError("policy_input must be a PolicyInput")
    if not discard_actions or not all(
        isinstance(action, DiscardAction) for action in discard_actions
    ):
        raise TypeError("discard_actions must be a non-empty tuple of DiscardAction")
    if type(deal_in_points) is not int or deal_in_points <= 0:
        raise ValueError("deal_in_points must be a positive int")

    seat = int(policy_input.self_seat)
    if not any(
        index != seat and player.riichi is not RiichiState.NONE
        for index, player in enumerate(policy_input.players)
    ):
        return AllLastPlacementAnalysis(AllLastPlacementStage.NO_OPPONENT_RIICHI)
    if not is_all_last(policy_input):
        return AllLastPlacementAnalysis(AllLastPlacementStage.NOT_ALL_LAST)
    concealed = policy_input.own_hand.concealed_tiles
    minimum_shanten = min(
        calculate_shanten(post_discard_concealed_hand(concealed, action.tile))
        for action in discard_actions
    )
    if minimum_shanten != 1:
        return AllLastPlacementAnalysis(AllLastPlacementStage.NOT_ONE_SHANTEN)

    hand_value = estimate_one_shanten_hand_value(policy_input, discard_actions)
    if policy_input.self_seat == policy_input.round.dealer_seat:
        hand_value *= _DEALER_REAL_FACTOR
    now, win, deals = placement_scenarios(policy_input, hand_value, deal_in_points)
    win_gain = win[seat] - now[seat]
    rank_now = _rank(now, seat)
    rank_win = _rank(win, seat)
    rank_deal = tuple(
        (riichi_seat, _rank(scores, seat)) for riichi_seat, scores in deals
    )
    values = {
        "hand_value": hand_value,
        "win_gain": win_gain,
        "rank_now": rank_now,
        "rank_win": rank_win,
        "rank_deal": rank_deal,
    }
    if any(_tied(scores, seat) for scores in (now, win, *(s for _, s in deals))):
        return AllLastPlacementAnalysis(AllLastPlacementStage.TIE_EXCLUDED, **values)
    if rank_win < rank_now and all(rank <= rank_now for _, rank in rank_deal):
        return AllLastPlacementAnalysis(AllLastPlacementStage.PUSH, **values)
    if rank_win == rank_now and any(rank > rank_now for _, rank in rank_deal):
        return AllLastPlacementAnalysis(AllLastPlacementStage.FOLD, **values)
    return AllLastPlacementAnalysis(AllLastPlacementStage.NO_RULE, **values)


class AllLastPlacementRiichiResponsePolicy(RiichiResponsePlacementAwareSpeedCallPolicy):
    """Issue #387: オーラスの着順変化によるリーチ下1向聴の押し / 降り（parentはRR）。"""

    def __init__(self, parameters: AllLastPlacementParameters) -> None:
        if not isinstance(parameters, AllLastPlacementParameters):
            raise TypeError("parameters must be AllLastPlacementParameters")
        super().__init__(RIICHI_RESPONSE_PARENT_PARAMETERS)
        self._placement_parameters = parameters

    @property
    def placement_parameters(self) -> AllLastPlacementParameters:
        return self._placement_parameters

    def _decide_discard(
        self,
        policy_input: PolicyInput,
        discard_actions: tuple[DiscardAction, ...],
    ) -> PolicyDecision:
        parameters = self._placement_parameters
        analysis = analyze_all_last_placement(
            policy_input, discard_actions, parameters.deal_in_points
        )
        if analysis.fires(parameters.rules):
            # RRの条件を上書きし、Champion（RRのparent）に直接選ばせる。
            if analysis.stage is AllLastPlacementStage.PUSH:
                return PlacementAwareSpeedCallPolicy._decide_discard(
                    self, _without_opponent_riichi(policy_input), discard_actions
                )
            return PlacementAwareSpeedCallPolicy._decide_discard(
                self,
                policy_input,
                _minimum_danger_actions(policy_input, discard_actions),
            )
        return super()._decide_discard(policy_input, discard_actions)


__all__ = [
    "ALL_LAST_PLACEMENT_SEARCH_SPACE_VERSION",
    "GATE_REACHED_STAGES",
    "RIICHI_RESPONSE_PARENT_PARAMETERS",
    "AllLastPlacementAnalysis",
    "AllLastPlacementParameters",
    "AllLastPlacementRiichiResponsePolicy",
    "AllLastPlacementRules",
    "AllLastPlacementStage",
    "all_last_placement_search_space",
    "analyze_all_last_placement",
    "is_all_last",
    "placement_scenarios",
]
