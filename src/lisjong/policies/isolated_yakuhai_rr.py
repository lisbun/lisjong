"""#403: RRの通常選択で最終同点になる孤立字牌に限り、役牌を残す。"""

from dataclasses import dataclass

from lisjong.hand_evaluation import calculate_shanten
from lisjong.hand_evaluation._shanten_common import calculate_thirteen_orphans_shanten
from lisjong.policies.all_last_placement_riichi_response import (
    RIICHI_RESPONSE_PARENT_PARAMETERS,
)
from lisjong.policies.finite_horizon_completion import _tile_type_counts
from lisjong.policies.riichi_response_placement_aware_speed_call import (
    RiichiResponsePlacementAwareSpeedCallPolicy,
)
from lisjong.policies.targeted_honor_release_terminal_progression import (
    TargetedHonorReleaseActivationStage,
    TargetedHonorReleaseAnalysis,
    TargetedHonorReleaseBranch,
)
from lisjong.policies.value_aware_two_step_ukeire import _dora_tile_type
from lisjong.policies.yakuhai_call_genbutsu_defense_finite_horizon_hand_value_aware import (
    _is_yakuhai,
)
from lisjong.policy_contract.action import DiscardAction
from lisjong.policy_contract.analysis_trace import AnalysisTrace
from lisjong.policy_contract.policy_decision import PolicyDecision
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.tile import TileCategory
from lisjong.structural_efficiency import (
    discard_action_sort_key,
    known_tile_counts,
    post_discard_concealed_hand,
)

_ORDINARY = frozenset(
    {
        TargetedHonorReleaseActivationStage.POSITIVE_COMPLETION,
        TargetedHonorReleaseActivationStage.PARENT_SHANTEN_TOO_CLOSE,
        TargetedHonorReleaseActivationStage.PARENT_ALREADY_HONOR,
    }
)


@dataclass(frozen=True, slots=True)
class IsolatedYakuhaiAnalysis(AnalysisTrace):
    """同じ判断中に行った置換。RRの記録は変更前の選択として区別する。"""

    parent: TargetedHonorReleaseAnalysis
    selected_action: DiscardAction


class IsolatedYakuhaiRRPolicy(RiichiResponsePlacementAwareSpeedCallPolicy):
    """固定RRの最終同点だけを扱う独立候補。R5再比較は結果を問わず対象外。"""

    def __init__(self) -> None:
        super().__init__(RIICHI_RESPONSE_PARENT_PARAMETERS)

    def _decide_discard(
        self, policy_input: PolicyInput, discard_actions: tuple[DiscardAction, ...]
    ) -> PolicyDecision:
        parent = super()._decide_discard(policy_input, discard_actions)
        action, trace = parent.action, parent.analysis
        hand = policy_input.own_hand
        if (
            len(discard_actions) < 2
            or not isinstance(action, DiscardAction)
            or not _is_yakuhai(policy_input, action.tile.tile_type)
            or not isinstance(trace, TargetedHonorReleaseAnalysis)
            or trace.activation_stage not in _ORDINARY
            or trace.branch is not TargetedHonorReleaseBranch.PUSH
            or hand.drawn_tile is None
            or len(hand.concealed_tiles) != 14
            or len(policy_input.players[policy_input.self_seat].discards) >= 6
            or any(
                p.melds or p.riichi is not RiichiState.NONE
                for p in policy_input.players
            )
        ):
            return parent

        known = known_tile_counts(policy_input)
        dora = {
            _dora_tile_type(t.tile_type) for t in policy_input.round.dora_indicators
        }

        def fresh(cut: DiscardAction) -> bool:
            kind = cut.tile.tile_type
            # 合法な手中牌の既知1枚は、孤立かつ公開0枚と同値。
            return (
                kind.category is TileCategory.HONOR
                and known.get(kind) == 1
                and kind not in dora
            )

        if not fresh(action):
            return parent
        guests = [
            cut
            for cut in discard_actions
            if fresh(cut) and not _is_yakuhai(policy_input, cut.tile.tile_type)
        ]
        if not guests:
            return parent
        # 14枚の最小向聴が0以下なら和了形または聴牌可能。自摸前の国士も除外する。
        if calculate_shanten(hand.concealed_tiles) <= 0:
            return parent
        before_draw = post_discard_concealed_hand(hand.concealed_tiles, hand.drawn_tile)
        if calculate_thirteen_orphans_shanten(_tile_type_counts(before_draw)) <= 2:
            return parent

        # 未見3の孤立非ドラ字牌を交換しても全構造分岐・重みとHVAの全比較値は
        # 不変。RRが選んだ一方と同じ最終同点集合に残るため、再探索は不要。
        selected = min(guests, key=discard_action_sort_key)
        return PolicyDecision(selected, IsolatedYakuhaiAnalysis(trace, selected))


__all__ = ["IsolatedYakuhaiRRPolicy", "IsolatedYakuhaiAnalysis"]
