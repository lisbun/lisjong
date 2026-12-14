"""#402: RRが見送る初副露のうち、通常ロン有役の即聴牌と直後打牌を選ぶ。"""

from dataclasses import dataclass, replace

from lisjong.belief.canonical_axes import wind_for_seat
from lisjong.hand_evaluation import calculate_shanten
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
from lisjong.policies.all_last_placement_riichi_response import (
    RIICHI_RESPONSE_PARENT_PARAMETERS,
)
from lisjong.policies.placement_aware_speed_call import (
    GameSituationMode,
    _speed_call_candidates,
    situation_mode,
)
from lisjong.policies.riichi_dama_branch import winning_tile_for
from lisjong.policies.riichi_response_placement_aware_speed_call import (
    RiichiResponsePlacementAwareSpeedCallPolicy,
)
from lisjong.policies.yakuhai_call_genbutsu_defense_finite_horizon_hand_value_aware import (
    _call_action_sort_key,
    _is_yakuhai,
    _kuikae_forbidden_tile_types,
    _remove_exact_consumed_tiles,
)
from lisjong.policy_contract.action import (
    ChiAction,
    DiscardAction,
    PassAction,
    PonAction,
)
from lisjong.policy_contract.analysis_trace import AnalysisTrace
from lisjong.policy_contract.decision_context import DecisionContext
from lisjong.policy_contract.meld import MeldKind
from lisjong.policy_contract.policy_decision import PolicyDecision
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.riichi import RiichiState
from lisjong.structural_efficiency import (
    discard_action_sort_key,
    effective_tile_types,
    known_tile_counts,
    post_discard_concealed_hand,
)

type _Call = ChiAction | PonAction


@dataclass(frozen=True, slots=True)
class YakuTenpaiAnalysis(AnalysisTrace):
    """この判断で比較した最良の組。鳴き応答時のdiscardはまだ適用されていない。"""

    selected_action: _Call | DiscardAction
    call: _Call
    discard: DiscardAction
    unseen: int
    minimum_ron: int


def _in_scope(state: PolicyInput) -> bool:
    return (
        state.own_hand.drawn_tile is None
        and state.round.live_wall_tiles_remaining > 0
        and all(p.riichi is RiichiState.NONE for p in state.players)
        and situation_mode(state) is not GameSituationMode.ALL_LAST_LAST_VALUE
    )


def _best(
    before: PolicyInput,
    calls: tuple[_Call, ...],
    legal: tuple[DiscardAction, ...] | None = None,
) -> YakuTenpaiAnalysis | None:
    """入口と成立後に同一の鳴き前手牌で採点。成立後は実際の合法打牌だけを使う。"""
    seat = before.self_seat
    hand = before.own_hand.concealed_tiles
    if len(hand) != 13 or calculate_shanten(hand) != 1:
        return None
    river = {d.tile.tile_type for d in before.players[seat].discards}
    known = known_tile_counts(before)
    context = WinContext(
        method=WinMethod.RON,
        seat_wind=wind_for_seat(seat, before.round.dealer_seat),
        prevailing_wind=before.round.round_wind,
        riichi=RiichiStatus.NONE,
        is_ippatsu=False,
        situation=WinSituation.NORMAL,
        dora_indicators=before.round.dora_indicators,
        ura_dora=UraDoraIndicators(()),
    )
    options: list[YakuTenpaiAnalysis] = []
    for call in calls:
        source = before.players[call.target].discards
        if (
            not source
            or source[-1].tile != call.called_tile
            or source[-1].called_by is not None
        ):
            continue
        kind = call.called_tile.tile_type
        if isinstance(call, PonAction) and (
            _is_yakuhai(before, kind) or sum(t.tile_type == kind for t in hand) != 2
        ):
            continue
        meld = ScoringMeld(
            MeldKind.CHI if isinstance(call, ChiAction) else MeldKind.PON,
            (*call.consumed_tiles, call.called_tile),
        )
        rest = tuple(_remove_exact_consumed_tiles(hand, call.consumed_tiles))
        forbidden = _kuikae_forbidden_tile_types(call)
        for tile in dict.fromkeys(rest):
            if tile.tile_type in forbidden:
                continue
            cut = DiscardAction(seat, tile, False)
            if legal is not None and cut not in legal:
                continue
            stable = post_discard_concealed_hand(rest, tile)
            if calculate_shanten(stable) != 0:
                continue
            waits = effective_tile_types(stable, 0)
            # 役なし側・未見ゼロも形待ちに含め、今切る牌の振聴も避ける。
            if any(w in river or w == tile.tile_type for w in waits):
                continue
            live = [w for w in waits if known.get(w, 0) < 4]
            unseen = sum(4 - known.get(w, 0) for w in live)
            if unseen < 2:
                continue
            physical = (*stable, *meld.tiles, *context.dora_indicators)
            points = []
            for wait in live:
                ready = WinningHand(stable, (meld,), winning_tile_for(wait, physical))
                result = evaluate_win(ready, context)
                if result.status is EvaluationStatus.NO_YAKU:
                    break
                if result.score is None:
                    raise ValueError(
                        "a structural wait did not complete the called hand"
                    )
                points.append(result.score.winner_points)
            else:
                selected = call if legal is None else cut
                options.append(
                    YakuTenpaiAnalysis(selected, call, cut, unseen, min(points))
                )
    return min(
        options,
        key=lambda o: (
            -o.unseen,
            -o.minimum_ron,
            _call_action_sort_key(o.call),
            discard_action_sort_key(o.discard),
        ),
        default=None,
    )


def _after_call(decision: DecisionContext) -> YakuTenpaiAnalysis | None:
    """成立した初副露だけを巻き戻す。前回の提案・他家の応答・履歴は保持しない。"""
    state = decision.input
    seat = state.self_seat
    own = state.players[seat]
    if len(own.melds) != 1 or not _in_scope(state):
        return None
    meld = own.melds[0]
    if meld.kind not in (MeldKind.CHI, MeldKind.PON):
        return None
    target, called = meld.from_seat, meld.called_tile
    if target is None or called is None or target == seat:
        return None
    source = state.players[target]
    if not source.discards:
        return None
    last = source.discards[-1]
    if last.called_by != seat or last.tile != called:
        return None
    consumed = list(meld.tiles)
    consumed.remove(called)
    cls = ChiAction if meld.kind is MeldKind.CHI else PonAction
    call = cls(seat, target, called, (consumed[0], consumed[1]))
    if isinstance(call, PonAction) and _is_yakuhai(state, called.tile_type):
        return None

    players = list(state.players)
    players[seat] = replace(own, melds=())
    players[target] = replace(
        source, discards=(*source.discards[:-1], replace(last, called_by=None))
    )
    hand = replace(
        state.own_hand, concealed_tiles=(*state.own_hand.concealed_tiles, *consumed)
    )
    before = replace(state, players=tuple(players), own_hand=hand)
    # 門前の非役牌でRRが採る経路は#199のみ。成立した鳴き単体の適格性で除外できる。
    if _speed_call_candidates(before, (call,), situation_mode(before)):
        return None
    return _best(before, (call,), decision.legal_actions)


class YakuTenpaiCallRRPolicy(RiichiResponsePlacementAwareSpeedCallPolicy):
    """通常ロン有役の即聴牌だけを追加する、固定RRからの独立候補。"""

    def __init__(self) -> None:
        super().__init__(RIICHI_RESPONSE_PARENT_PARAMETERS)
        require_scoring_backend()

    def _decide(self, decision: DecisionContext) -> PolicyDecision:
        state = decision.input
        if state.own_hand.drawn_tile is None and all(
            isinstance(a, DiscardAction) and not a.tsumogiri
            for a in decision.legal_actions
        ):
            after = _after_call(decision)
            if after is not None:
                return PolicyDecision(after.selected_action, after)
        parent = super()._decide(decision)
        if (
            not isinstance(parent.action, PassAction)
            or state.players[state.self_seat].melds
        ):
            return parent
        calls = tuple(
            a for a in decision.legal_actions if isinstance(a, (ChiAction, PonAction))
        )
        if not calls or not _in_scope(state):
            return parent
        if any(
            isinstance(a, PonAction) and _is_yakuhai(state, a.called_tile.tile_type)
            for a in calls
        ):
            return parent
        offer = _best(state, calls)
        return parent if offer is None else PolicyDecision(offer.selected_action, offer)


__all__ = ["YakuTenpaiCallRRPolicy", "YakuTenpaiAnalysis"]
