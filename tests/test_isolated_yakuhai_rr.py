"""#403: 合成牌姿でRRの実選択、最終同点集合、R5と対象外の完全一致を検査。"""

import unittest
from dataclasses import replace
from unittest.mock import patch

from test_placement_aware_speed_call_policy import (
    PASS,
    _chi_meld,
    _discards,
    _hand,
    _input,
    _player,
    _tile,
)

from lisjong.policies.all_last_placement_riichi_response import (
    RIICHI_RESPONSE_PARENT_PARAMETERS,
)
from lisjong.policies.finite_horizon_completion import (
    DEFAULT_HORIZON,
    _evaluate_completion_masses,
    _FiniteHorizonEvaluator,
    _root_remaining_counts,
)
from lisjong.policies.hand_value_aware_two_step_ukeire import (
    _evaluate_and_choose_discard,
)
from lisjong.policies.isolated_yakuhai_rr import (
    IsolatedYakuhaiAnalysis,
    IsolatedYakuhaiRRPolicy,
)
from lisjong.policies.riichi_response_placement_aware_speed_call import (
    RiichiResponsePlacementAwareSpeedCallPolicy,
)
from lisjong.policies.targeted_honor_release_terminal_progression import (
    TargetedHonorReleaseActivationStage as Stage,
)
from lisjong.policy_contract.action import RiichiAction, TsumoAction
from lisjong.policy_contract.decision_context import DecisionContext
from lisjong.policy_contract.meld import MeldKind, PublicMeld
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.seat import Seat
from lisjong.policy_contract.wind import Wind

NEAR = "123m22456p3478s13z"
FAR = "2357m246p3489s123z"
R5 = "12345m249p78s1234z"


def turn(
    hand=NEAR, *, drawn="3z", dealer=Seat.SEAT_0, indicator="7z", history="", **kwargs
):
    state = _input(
        hand, drawn=drawn, dealer_seat=dealer, dora_indicators=indicator, **kwargs
    )
    players = list(state.players)
    players[0] = replace(players[0], discards=_player(discards=history).discards)
    state = replace(state, players=tuple(players))
    actions = tuple(
        replace(a, tsumogiri=a.tile == state.own_hand.drawn_tile)
        for a in _discards(state)
    )
    return DecisionContext(state, actions)


def finalists(d):
    """テストでのみ全候補を再探索。HVAの最終段に達した全ての同点を取得。"""
    values = _evaluate_completion_masses(
        d.input,
        d.legal_actions,
        _root_remaining_counts(d.input),
        DEFAULT_HORIZON,
        _FiniteHorizonEvaluator(),
    )
    best = max(x.completion_mass for x in values)
    pick, snapshots = _evaluate_and_choose_discard(
        d.input, tuple(x.action for x in values if x.completion_mass == best)
    )
    last = [x for x in snapshots if x.second_step_ukeire_score is not None]
    top = max(x.second_step_ukeire_score for x in last)
    return pick, {x.action for x in last if x.second_step_ukeire_score == top}, best


class IsolatedYakuhaiTest(unittest.TestCase):
    def setUp(self):
        self.rr = RiichiResponsePlacementAwareSpeedCallPolicy(
            RIICHI_RESPONSE_PARENT_PARAMETERS
        )
        self.ai = IsolatedYakuhaiRRPolicy()
        self.assertEqual(self.ai.parameters, self.rr.parameters)

    def unchanged(self, d):
        self.assertEqual(
            self.ai.choose_action_with_analysis(d),
            self.rr.choose_action_with_analysis(d),
        )

    def test_reference_max_mass_and_all_zero_with_multiple_guests(self):
        for d, positive, guest in [(turn(), True, "3z"), (turn(FAR), False, "2z")]:
            with self.subTest(positive=positive):
                parent = self.rr.choose_action_with_analysis(d)
                choice = self.ai.choose_action_with_analysis(d)
                original, tie, mass = finalists(d)
                self.assertEqual(positive, mass > 0)
                self.assertEqual(original, parent.action)
                self.assertEqual(original.tile, _tile("1z"))
                self.assertEqual(choice.action.tile, _tile(guest))
                self.assertIn(original, tie)
                self.assertIn(choice.action, tie)
                self.assertIn(choice.action, d.legal_actions)
                self.assertEqual(choice.action.tsumogiri, positive)
                self.assertIsInstance(choice.analysis, IsolatedYakuhaiAnalysis)
                self.assertEqual(choice.analysis.parent, parent.analysis)
                self.assertEqual(choice.analysis.selected_action, choice.action)
                self.assertEqual(
                    self.ai.choose_action(
                        replace(d, legal_actions=d.legal_actions[::-1])
                    ),
                    choice.action,
                )

    def test_replacement_does_not_repeat_parent_search(self):
        with patch(
            "lisjong.policies.targeted_honor_release_terminal_progression."
            "_evaluate_completion_masses",
            wraps=_evaluate_completion_masses,
        ) as search:
            self.assertEqual(self.ai.choose_action(turn()).tile, _tile("3z"))
            search.assert_called_once()

    def test_east_south_round_only_and_seat_only(self):
        for d in (
            turn(dealer=Seat.SEAT_1),  # north seat, east round
            turn(round_wind=Wind.SOUTH),  # east seat, south round
            turn(NEAR.replace("13z", "23z"), dealer=Seat.SEAT_3, round_wind=Wind.SOUTH),
            turn(history="55566z"),  # sixth discard
        ):
            self.assertNotEqual(self.rr.choose_action(d).tile, _tile("3z"))
            self.assertEqual(self.ai.choose_action(d).tile, _tile("3z"))

    def test_r5_switch_from_suited_finalist_stays_intact(self):
        d = turn(R5)
        original, tie, _ = finalists(d)
        self.assertEqual(original.tile, _tile("9p"))
        self.assertTrue({_tile("1z"), _tile("3z")} <= {a.tile for a in tie})
        result = self.rr.choose_action_with_analysis(d)
        self.assertIs(result.analysis.activation_stage, Stage.R5_HONOR_ONLY_SWITCH)
        self.assertEqual(result.action.tile, _tile("1z"))
        self.unchanged(d)

    def test_guards_and_no_other_yakuhai_preference(self):
        for d in (
            turn(history="555666z"),
            turn(indicator="2z"),  # west is dora
            turn(indicator="4z"),  # east is dora
            turn(history="3z"),
            turn(history="1z"),
            turn(NEAR.replace("13z", "35z")),  # dragon and guest: guest already first
            turn(NEAR.replace("13z", "15z"), drawn="5z"),  # both yakuhai
            turn("123m22456p3478s11z", drawn="1z"),  # pair
            turn("123m456p789s12m113z"),  # tenpai possible
            turn("119m19p19s1234567z"),  # thirteen orphans
            turn(drawn=None),
            turn(riichi_discards="7p"),
        ):
            with self.subTest(hand=d.input.own_hand):
                self.unchanged(d)

    def test_meld_kan_riichi_forced_and_no_illegal_guest(self):
        d = turn()
        for opponent in (
            _player(melds=(_chi_meld("456m"),)),
            _player(melds=(PublicMeld(MeldKind.ANKAN, _hand("8888m"), None, None),)),
            _player(riichi=RiichiState.DECLARED, discards="7p"),
        ):
            state = replace(d.input, players=(*d.input.players[:3], opponent))
            self.unchanged(replace(d, input=state))
        for actions in (
            (PASS,),
            (next(a for a in d.legal_actions if a.tile == _tile("1z")),),
            tuple(a for a in d.legal_actions if a.tile != _tile("3z")),
            (*d.legal_actions, RiichiAction(Seat.SEAT_0)),
            (*d.legal_actions, TsumoAction(Seat.SEAT_0, _tile("3z"))),
        ):
            self.unchanged(replace(d, legal_actions=actions))

    def test_called_hand_and_post_call(self):
        for draw in (None, "3z"):
            self.unchanged(
                turn("22456p3478s13z", drawn=draw, own_melds=(_chi_meld("123m"),))
            )

    def test_exclude_near_kokushi_even_on_tied_honors(self):
        d = turn("19m19p123s1234567z", indicator="5p")
        choices = tuple(
            a for a in d.legal_actions if a.tile in (_tile("1z"), _tile("3z"))
        )
        d = replace(d, legal_actions=choices)
        self.assertEqual(self.rr.choose_action(d).tile, _tile("1z"))
        self.unchanged(d)
