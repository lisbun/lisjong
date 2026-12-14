"""合成した応答と直後打牌。実戦の記録や副露の成否は入力しない。"""

import unittest
from dataclasses import replace
from unittest.mock import patch

from test_placement_aware_speed_call_policy import (
    ALL_LAST_FAR_LAST,
    PASS,
    TANYAO_ONE_SHANTEN,
    _chi,
    _discards,
    _input,
    _player,
    _pon,
    _tile,
)

from lisjong.hand_evaluation.scoring import evaluate_win
from lisjong.policies.all_last_placement_riichi_response import (
    RIICHI_RESPONSE_PARENT_PARAMETERS,
)
from lisjong.policies.riichi_response_placement_aware_speed_call import (
    RiichiResponsePlacementAwareSpeedCallPolicy,
)
from lisjong.policies.yaku_tenpai_call_rr import (
    YakuTenpaiAnalysis,
    YakuTenpaiCallRRPolicy,
)
from lisjong.policy_contract.action import ChiAction, DiscardAction, RonAction
from lisjong.policy_contract.decision_context import DecisionContext
from lisjong.policy_contract.discard import Discard
from lisjong.policy_contract.meld import MeldKind, PublicMeld
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.seat import Seat

CHI = _chi("1m", "23m")
WHITE = "239m22456p78s555z"
SANSHOKU = "239m12346p12377s"


def offer(hand=WHITE, call=CHI, *, own="", visible="", **kwargs):
    state = _input(hand, dora_indicators="3z", **kwargs)
    players = list(state.players)
    players[0] = replace(players[0], discards=_player(discards=own).discards)
    source = players[call.target]
    river = _player(discards=visible).discards
    players[call.target] = replace(
        source,
        discards=(
            *river,
            Discard(call.called_tile, False, len(river) + len(own), None),
        ),
    )
    return DecisionContext(replace(state, players=tuple(players)), (PASS, call))


def applied(d):
    call = d.legal_actions[-1]
    state = d.input
    hand = list(state.own_hand.concealed_tiles)
    for t in call.consumed_tiles:
        hand.remove(t)
    players = list(state.players)
    source = players[call.target]
    river = source.discards
    players[call.target] = replace(
        source, discards=(*river[:-1], replace(river[-1], called_by=call.actor))
    )
    kind = MeldKind.CHI if isinstance(call, ChiAction) else MeldKind.PON
    meld = PublicMeld(
        kind, (*call.consumed_tiles, call.called_tile), call.target, call.called_tile
    )
    players[0] = replace(players[0], melds=(meld,))
    after = replace(
        state,
        players=tuple(players),
        own_hand=replace(state.own_hand, concealed_tiles=tuple(hand)),
    )
    return DecisionContext(after, _discards(after))


class YakuTenpaiCallTest(unittest.TestCase):
    def setUp(self):
        self.rr = RiichiResponsePlacementAwareSpeedCallPolicy(
            RIICHI_RESPONSE_PARENT_PARAMETERS
        )
        self.ai = YakuTenpaiCallRRPolicy()
        self.assertEqual(self.ai.parameters, self.rr.parameters)

    def unchanged(self, d):
        self.assertEqual(
            self.ai.choose_action_with_analysis(d),
            self.rr.choose_action_with_analysis(d),
        )

    def test_first_call_then_real_legal_discard_even_on_fresh_instance(self):
        for d, unseen in [
            (offer(), 8),
            (offer("119m22456p78s555z", _pon("1m")), 8),
            (offer(SANSHOKU), 4),
        ]:
            with self.subTest(d=d.input.own_hand):
                self.assertEqual(self.rr.choose_action(d), PASS)
                choice = self.ai.choose_action_with_analysis(d)
                self.assertEqual(choice.action, d.legal_actions[-1])
                self.assertIsInstance(choice.analysis, YakuTenpaiAnalysis)
                self.assertEqual(choice.analysis.selected_action, choice.action)
                self.assertEqual(choice.analysis.unseen, unseen)
                self.assertGreater(choice.analysis.minimum_ron, 0)
                self.assertEqual(
                    self.ai.choose_action(
                        replace(d, legal_actions=d.legal_actions[::-1])
                    ),
                    choice.action,
                )
                after = applied(d)
                cut = YakuTenpaiCallRRPolicy().choose_action_with_analysis(after)
                self.assertIn(cut.action, after.legal_actions)
                self.assertEqual(
                    cut.action, DiscardAction(Seat.SEAT_0, _tile("9m"), False)
                )
                self.assertEqual(cut.action, choice.analysis.discard)
                self.assertEqual(cut.analysis.selected_action, cut.action)
                self.assertEqual(cut.analysis.unseen, choice.analysis.unseen)
                self.assertEqual(cut.analysis.minimum_ron, choice.analysis.minimum_ron)

    def test_competing_chi_prefer_more_live_copies_independent_of_order(self):
        wide, narrow = _chi("3m", "12m"), _chi("3m", "45m")
        d = offer("12459m22456p555z", wide)
        for calls in ((wide, narrow), (narrow, wide)):
            choice = self.ai.choose_action_with_analysis(
                replace(d, legal_actions=(*calls, PASS))
            )
            self.assertEqual(choice.action, wide)
            self.assertEqual(choice.analysis.unseen, 7)

    def test_no_yaku_partial_furiten_and_unseen_threshold(self):
        for d in (
            offer("239m456789p2377s"),  # 1s/4s, neither scores
            offer("239m123456p2377s"),  # sanshoku on 1s only
            offer(own="6s"),
            offer(
                own="6s", visible="666s"
            ),  # even the exhausted side makes the hand furiten
            offer(SANSHOKU, visible="555p"),
            offer(SANSHOKU, visible="0555p"),
        ):
            self.assertEqual(self.ai.choose_action(d), PASS)
        ok = self.ai.choose_action_with_analysis(offer(SANSHOKU, visible="55p"))
        self.assertEqual(ok.action, CHI)
        self.assertEqual(ok.analysis.unseen, 2)

    def test_same_rank_and_suji_kuikae_and_exact_red_consumption(self):
        for h in ["123m22456p78s555z", "234m22456p78s555z"]:
            # The only superfluous tile is 1m or 4m after calling 1m on 23m.
            self.assertEqual(self.ai.choose_action(offer(h)), PASS)
        red = offer("069m22456p78s555z", _chi("4m", "06m"))
        self.assertEqual(self.ai.choose_action(red), red.legal_actions[-1])
        self.assertEqual(self.ai.choose_action(applied(red)).tile, _tile("9m"))

    def test_keep_existing_calls_and_post_call_actions(self):
        for d in (
            offer(TANYAO_ONE_SHANTEN, _chi("2m", "34m")),
            offer("239m22456p78s55z1z", _pon("5z")),
        ):
            self.assertNotEqual(self.rr.choose_action(d), PASS)
            self.unchanged(d)
            self.unchanged(applied(d))

    def test_reach_value_no_wall_and_three_copy_pon(self):
        d = offer()
        players = list(d.input.players)
        players[1] = replace(players[1], riichi=RiichiState.DECLARED)
        for other in (
            replace(d, input=replace(d.input, players=tuple(players))),
            offer(riichi_discards="8p"),
            offer(**ALL_LAST_FAR_LAST),
            replace(
                d,
                input=replace(
                    d.input, round=replace(d.input.round, live_wall_tiles_remaining=0)
                ),
            ),
            offer("111m22456p78s555z", _pon("1m")),
        ):
            self.unchanged(other)

    def test_declined_or_superseded_offer_cannot_arm_a_future_discard(self):
        self.assertEqual(self.ai.choose_action(offer()), CHI)
        d = offer("239m456789p2377s")
        self.unchanged(applied(d))
        self.unchanged(DecisionContext(d.input, (PASS,)))
        ron = RonAction(CHI.actor, CHI.target, CHI.called_tile)
        self.assertEqual(
            self.ai.choose_action(replace(d, legal_actions=(*d.legal_actions, ron))),
            ron,
        )
        after = applied(offer())
        actual = next(a for a in after.legal_actions if a.tile == _tile("7s"))
        self.unchanged(replace(after, legal_actions=(actual,)))
        players = list(after.input.players)
        players[3] = _player(discards="1m")
        self.unchanged(
            replace(after, input=replace(after.input, players=tuple(players)))
        )

    def test_score_once_per_live_wait_on_each_side_of_the_call(self):
        d = offer()
        with patch(
            "lisjong.policies.yaku_tenpai_call_rr.evaluate_win", wraps=evaluate_win
        ) as score:
            self.assertEqual(self.ai.choose_action(d), CHI)
            self.assertEqual(score.call_count, 2)
            score.reset_mock()
            self.assertEqual(self.ai.choose_action(applied(d)).tile, _tile("9m"))
            self.assertEqual(score.call_count, 2)

    def test_does_not_score_unrelated_pass_or_forced_play(self):
        d = offer()
        with patch(
            "lisjong.policies.yaku_tenpai_call_rr.evaluate_win",
            side_effect=AssertionError,
        ):
            self.unchanged(replace(d, legal_actions=(PASS,)))
            self.unchanged(offer(riichi_discards="6s"))
