"""Issue #387 オーラスの着順変化によるリーチ下押し引き候補のfocused deterministic tests。"""

import ast
import inspect
import unittest
from dataclasses import replace
from fractions import Fraction
from unittest import mock

from test_riichi_response_policy import (
    GENBUTSU_3S,
    NO_GENBUTSU,
    ONE_SHANTEN,
    _decision,
    _input,
    _tile,
)

import lisjong.policies.all_last_placement_riichi_response as all_last
import lisjong.policies.riichi_response_placement_aware_speed_call as response
from lisjong.policies import (
    AllLastPlacementParameters,
    AllLastPlacementRiichiResponsePolicy,
    AllLastPlacementRules,
    PlacementAwareSpeedCallPolicy,
    RiichiResponseParameters,
    RiichiResponsePlacementAwareSpeedCallPolicy,
    all_last_placement_search_space,
)
from lisjong.policies.all_last_placement_riichi_response import (
    AllLastPlacementStage,
    analyze_all_last_placement,
    placement_scenarios,
)
from lisjong.policies.placement_aware_speed_call import (
    GameSituationMode,
    situation_mode,
)
from lisjong.policy_contract.meld import MeldKind, PublicMeld
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.seat import Seat
from lisjong.policy_contract.tile import Tile
from lisjong.policy_contract.wind import Wind

DORA_ZERO = "1p"  # V = 2,000（子）
DORA_ONE = "7s"  # V = 3,900（子）、RRのpush-dora-1を満たす
DORA_THREE = "7s4p"  # dora 3枚: RRのfold-dora-1を満たさない

HAKU_PON = PublicMeld(
    kind=MeldKind.PON,
    tiles=(_tile("5z"),) * 3,
    from_seat=Seat.SEAT_2,
    called_tile=_tile("5z"),
)


def _all_last(
    scores: tuple[int, int, int, int],
    *,
    riichi_seats: tuple[int, ...] = (1,),
    riichi_discards: str = GENBUTSU_3S,
    dora: str = DORA_ZERO,
    honba: int = 0,
    sticks: int = 0,
    dealer: int = 3,
    round_wind: Wind = Wind.SOUTH,
    hand_number: int = 4,
    concealed: str = ONE_SHANTEN,
    own_melds: tuple[PublicMeld, ...] = (),
    live_wall: int = 40,
) -> PolicyInput:
    """自席はSEAT_0。riichi_seatsの他家はriichi_discardsを河に持つリーチ者。"""
    base = _input(
        concealed,
        drawn="1z",
        riichi_discards=riichi_discards,
        dora_indicators=dora,
        live_wall=live_wall,
        own_melds=own_melds,
    )
    riichi_player = base.players[1]
    plain_player = base.players[2]
    players = tuple(
        replace(base.players[0], score=score)
        if index == 0
        else replace(
            riichi_player if index in riichi_seats else plain_player, score=score
        )
        for index, score in enumerate(scores)
    )
    return replace(
        base,
        players=players,
        round=replace(
            base.round,
            round_wind=round_wind,
            hand_number=hand_number,
            dealer_seat=Seat(dealer),
            honba=honba,
            riichi_sticks=sticks,
        ),
    )


def _discards(policy_input: PolicyInput):
    return _decision(policy_input).legal_actions


def _analyze(policy_input: PolicyInput, deal_in: int = 3900):
    return analyze_all_last_placement(policy_input, _discards(policy_input), deal_in)


def _fixed_value(value: int | Fraction):
    return mock.patch.object(
        all_last,
        "estimate_one_shanten_hand_value",
        return_value=Fraction(value),
    )


def _parameters(deal_in: int = 3900, rules=AllLastPlacementRules.BOTH):
    return AllLastPlacementParameters(deal_in_points=deal_in, rules=rules)


def _choose(parameters: AllLastPlacementParameters, policy_input: PolicyInput) -> Tile:
    policy = AllLastPlacementRiichiResponsePolicy(parameters)
    return policy.choose_action(_decision(policy_input)).tile  # type: ignore[union-attr]


RR = RiichiResponseParameters(
    push_minimum_dora=1, push_minimum_live_wall=24, fold_maximum_dora=1
)


def _rr(policy_input: PolicyInput) -> Tile:
    policy = RiichiResponsePlacementAwareSpeedCallPolicy(RR)
    return policy.choose_action(_decision(policy_input)).tile  # type: ignore[union-attr]


def _champion(policy_input: PolicyInput) -> Tile:
    return PlacementAwareSpeedCallPolicy().choose_action(_decision(policy_input)).tile  # type: ignore[union-attr]


def _champion_without_riichi(policy_input: PolicyInput) -> Tile:
    return _champion(response._without_opponent_riichi(policy_input))


def _minimum_danger(policy_input: PolicyInput) -> set[Tile]:
    return {
        action.tile
        for action in response._minimum_danger_actions(
            policy_input, _discards(policy_input)
        )
    }


# PUSH（L = 3,900）: 現在2着、和了（2,000 + 供託1,000）で1着、3,900の放銃でも2着。
# L = 8,000ではリーチ者に抜かれて3着になり、どちらの規則も発動しない。
PUSH_SCORES = (30000, 20000, 31000, 19000)
# FOLD: 現在2着、和了しても2着のまま、放銃するとリーチ者に抜かれて3着。
FOLD_SCORES = (30000, 27000, 40000, 3000)


class ParametersTest(unittest.TestCase):
    def test_rejects_invalid_values(self) -> None:
        for value in (0, -1, True, 3900.0):
            with self.assertRaises(ValueError):
                _parameters(deal_in=value)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AllLastPlacementParameters(deal_in_points=3900, rules="both")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AllLastPlacementRiichiResponsePolicy(RR)  # type: ignore[arg-type]

    def test_identity_is_derived_from_values(self) -> None:
        self.assertEqual(
            _parameters(8000, AllLastPlacementRules.FOLD_ONLY).identity,
            "riichi-response-all-last-placement-v1:deal-in-8000:rules-fold",
        )

    def test_search_space_is_six_candidates_in_fixed_order(self) -> None:
        space = all_last_placement_search_space()
        self.assertEqual(space, all_last_placement_search_space())
        self.assertEqual(
            [(item.deal_in_points, item.rules.value) for item in space],
            [
                (3900, "push"),
                (3900, "fold"),
                (3900, "both"),
                (8000, "push"),
                (8000, "fold"),
                (8000, "both"),
            ],
        )
        self.assertEqual(len({item.identity for item in space}), 6)
        self.assertEqual(
            all_last.ALL_LAST_PLACEMENT_SEARCH_SPACE_VERSION,
            "all-last-placement-search-space-v1",
        )

    def test_parent_is_rr(self) -> None:
        self.assertEqual(all_last.RIICHI_RESPONSE_PARENT_PARAMETERS, RR)
        policy = AllLastPlacementRiichiResponsePolicy(_parameters())
        self.assertIsInstance(policy, RiichiResponsePlacementAwareSpeedCallPolicy)
        self.assertEqual(policy.parameters, RR)
        self.assertEqual(
            policy.parameters.identity,
            "placement-aware-speed-call-riichi-response-v1"
            ":push-dora-1:push-wall-24:fold-dora-1",
        )

    def test_rules_flags(self) -> None:
        self.assertEqual(
            [(r.push_enabled, r.fold_enabled) for r in AllLastPlacementRules],
            [(True, False), (False, True), (True, True)],
        )


class ScenarioTest(unittest.TestCase):
    def test_honba_and_riichi_sticks_move_points(self) -> None:
        policy_input = _all_last(
            (30000, 25000, 28000, 17000), honba=2, sticks=3, riichi_seats=(1, 3)
        )
        now, win, deals = placement_scenarios(policy_input, Fraction(2000), 3900)
        self.assertEqual(now, (30000, 25000, 28000, 17000))
        # 和了: 2,000 + 供託3,000 + 本場600。相手は不変。
        self.assertEqual(win, (35600, 25000, 28000, 17000))
        # 放銃: 自分 −(3,900 + 600)、リーチ者 +(3,900 + 600 + 3,000)。
        self.assertEqual(
            deals,
            (
                (1, (25500, 32500, 28000, 17000)),
                (3, (25500, 25000, 28000, 24500)),
            ),
        )

    def test_rank_uses_all_four_players(self) -> None:
        # 設計レビューの例: 非リーチのSEAT_3に抜かれる放銃。
        policy_input = _all_last((30000, 6000, 34000, 29000))
        with _fixed_value(5200):
            analysis = _analyze(policy_input)
        self.assertEqual((analysis.rank_now, analysis.rank_win), (2, 1))
        self.assertEqual(analysis.rank_deal, ((1, 3),))
        self.assertIs(analysis.stage, AllLastPlacementStage.NO_RULE)

    def test_dealer_value_is_converted_back_to_real_points(self) -> None:
        policy_input = _all_last(PUSH_SCORES, dealer=0, sticks=1, honba=1)
        with _fixed_value(2000):
            analysis = _analyze(policy_input)
        self.assertEqual(analysis.hand_value, 3000)
        self.assertEqual(analysis.win_gain, 3000 + 1000 + 300)

    def test_real_estimate_is_used_for_children(self) -> None:
        analysis = _analyze(_all_last(PUSH_SCORES, sticks=1))
        self.assertEqual(analysis.hand_value, 2000)
        self.assertEqual(analysis.win_gain, 3000)
        self.assertIs(analysis.stage, AllLastPlacementStage.PUSH)


class GateTest(unittest.TestCase):
    def test_gate_order(self) -> None:
        cases = (
            (
                _all_last(PUSH_SCORES, riichi_seats=()),
                AllLastPlacementStage.NO_OPPONENT_RIICHI,
            ),
            (
                _all_last(PUSH_SCORES, round_wind=Wind.SOUTH, hand_number=3),
                AllLastPlacementStage.NOT_ALL_LAST,
            ),
            (
                _all_last(PUSH_SCORES, concealed="123m45655p34789s1z"),
                AllLastPlacementStage.NOT_ONE_SHANTEN,
            ),
            (
                _all_last(PUSH_SCORES, concealed="1239m4555p3478s12z"),
                AllLastPlacementStage.NOT_ONE_SHANTEN,
            ),
        )
        for policy_input, stage in cases:
            with self.subTest(stage=stage):
                analysis = _analyze(policy_input)
                self.assertIs(analysis.stage, stage)
                self.assertFalse(analysis.gate_reached)
                self.assertIsNone(analysis.rank_now)

    def test_is_all_last(self) -> None:
        for wind, number, expected in (
            (Wind.EAST, 4, False),
            (Wind.SOUTH, 3, False),
            (Wind.SOUTH, 4, True),
            (Wind.WEST, 1, True),
            (Wind.NORTH, 2, True),
        ):
            policy_input = _all_last(PUSH_SCORES, round_wind=wind, hand_number=number)
            self.assertIs(all_last.is_all_last(policy_input), expected)
        with self.assertRaises(TypeError):
            all_last.is_all_last(None)  # type: ignore[arg-type]

    def test_west_round_is_all_last(self) -> None:
        policy_input = _all_last(
            PUSH_SCORES, sticks=1, round_wind=Wind.WEST, hand_number=1
        )
        self.assertIs(_analyze(policy_input).stage, AllLastPlacementStage.PUSH)

    def test_rejects_invalid_arguments(self) -> None:
        policy_input = _all_last(PUSH_SCORES)
        with self.assertRaises(TypeError):
            analyze_all_last_placement(policy_input, (), 3900)
        with self.assertRaises(ValueError):
            analyze_all_last_placement(policy_input, _discards(policy_input), 0)


class TieTest(unittest.TestCase):
    def _stage(self, scores, value=2000, deal_in=3900, **kwargs):
        with _fixed_value(value):
            return _analyze(_all_last(scores, **kwargs), deal_in).stage

    def test_current_tie_is_excluded(self) -> None:
        self.assertIs(
            self._stage((30000, 20000, 30000, 20000)),
            AllLastPlacementStage.TIE_EXCLUDED,
        )

    def test_win_tie_is_excluded(self) -> None:
        # 30,000 + 2,000 + 供託1,000 = 33,000 = SEAT_2。
        self.assertIs(
            self._stage((30000, 20000, 33000, 17000), sticks=1),
            AllLastPlacementStage.TIE_EXCLUDED,
        )

    def test_deal_in_tie_with_a_non_riichi_player_is_excluded(self) -> None:
        # 30,000 − 3,900 = 26,100 = SEAT_3。
        self.assertIs(
            self._stage((30000, 20000, 31000, 26100), sticks=1),
            AllLastPlacementStage.TIE_EXCLUDED,
        )

    def test_deal_in_tie_with_the_riichi_player_is_excluded(self) -> None:
        # 自分 26,100 = リーチ者 21,200 + 3,900 + 1,000。
        self.assertIs(
            self._stage((30000, 21200, 31000, 17800), sticks=1),
            AllLastPlacementStage.TIE_EXCLUDED,
        )

    def test_opponent_ties_do_not_exclude(self) -> None:
        self.assertIs(
            self._stage((30000, 20000, 31000, 20000), sticks=1),
            AllLastPlacementStage.PUSH,
        )

    def test_tie_excluded_decision_equals_rr(self) -> None:
        policy_input = _all_last((30000, 20000, 30000, 20000), dora=DORA_ONE)
        for parameters in all_last_placement_search_space():
            with self.subTest(parameters=parameters.identity):
                self.assertEqual(_choose(parameters, policy_input), _rr(policy_input))


class RuleBoundaryTest(unittest.TestCase):
    def test_push_requires_every_deal_in_to_keep_the_rank(self) -> None:
        with _fixed_value(2000):
            self.assertIs(
                _analyze(_all_last(PUSH_SCORES, sticks=1), 3900).stage,
                AllLastPlacementStage.PUSH,
            )
            analysis = _analyze(_all_last(PUSH_SCORES, sticks=1), 8000)
        self.assertEqual(analysis.rank_deal, ((1, 3),))
        self.assertIs(analysis.stage, AllLastPlacementStage.NO_RULE)

    def test_push_requires_rank_improvement(self) -> None:
        # 和了しても 30,000 + 2,000 < 33,000。放銃でも2着のまま -> どちらもなし。
        with _fixed_value(2000):
            analysis = _analyze(_all_last((30000, 20000, 33000, 17000)))
        self.assertEqual((analysis.rank_now, analysis.rank_win), (2, 2))
        self.assertIs(analysis.stage, AllLastPlacementStage.NO_RULE)

    def test_fold_when_any_riichi_player_overtakes(self) -> None:
        # 2人リーチ: SEAT_1への放銃では3着、SEAT_3への放銃では2着のまま。
        with _fixed_value(2000):
            analysis = _analyze(
                _all_last((30000, 22000, 40000, 10000), riichi_seats=(1, 3), sticks=2)
            )
        self.assertEqual(analysis.rank_deal, ((1, 3), (3, 2)))
        self.assertIs(analysis.stage, AllLastPlacementStage.FOLD)

    def test_push_requires_all_riichi_players(self) -> None:
        # 和了で1着。SEAT_3への放銃は2着のまま、SEAT_1への放銃は3着 -> PUSHしない。
        with _fixed_value(5000):
            analysis = _analyze(
                _all_last((30000, 24000, 31000, 10000), riichi_seats=(1, 3), sticks=2)
            )
        self.assertEqual((analysis.rank_now, analysis.rank_win), (2, 1))
        self.assertEqual(analysis.rank_deal, ((1, 3), (3, 2)))
        self.assertIs(analysis.stage, AllLastPlacementStage.NO_RULE)

    def test_top_never_pushes(self) -> None:
        for value in (1000, 8000, 32000):
            for scores in ((40000, 30000, 20000, 10000), (30100, 30000, 25000, 14900)):
                with self.subTest(value=value, scores=scores), _fixed_value(value):
                    analysis = _analyze(_all_last(scores))
                    self.assertEqual(analysis.rank_now, 1)
                    self.assertIsNot(analysis.stage, AllLastPlacementStage.PUSH)
        # 僅差のトップは、放銃で抜かれればFOLD。
        with _fixed_value(2000):
            self.assertIs(
                _analyze(_all_last((30100, 30000, 25000, 14900))).stage,
                AllLastPlacementStage.FOLD,
            )

    def test_last_pushes_when_the_win_climbs(self) -> None:
        scores = (10000, 20000, 25000, 45000)
        with _fixed_value(12000):
            analysis = _analyze(_all_last(scores))
        self.assertEqual((analysis.rank_now, analysis.rank_win), (4, 3))
        self.assertEqual(analysis.rank_deal, ((1, 4),))
        self.assertIs(analysis.stage, AllLastPlacementStage.PUSH)
        with _fixed_value(2000):
            self.assertIs(
                _analyze(_all_last(scores)).stage, AllLastPlacementStage.NO_RULE
            )

    def test_fires_depends_on_enabled_rules(self) -> None:
        push = all_last.AllLastPlacementAnalysis(AllLastPlacementStage.PUSH)
        fold = all_last.AllLastPlacementAnalysis(AllLastPlacementStage.FOLD)
        none = all_last.AllLastPlacementAnalysis(AllLastPlacementStage.NO_RULE)
        rules = AllLastPlacementRules
        self.assertEqual([push.fires(r) for r in rules], [True, False, True])
        self.assertEqual([fold.fires(r) for r in rules], [False, True, True])
        self.assertEqual([none.fires(r) for r in rules], [False, False, False])


class OverrideTest(unittest.TestCase):
    """発動した規則がRRの条件を上書きすることと、発動しない規則はRRと一致すること。"""

    def test_push_without_rr_push_conditions(self) -> None:
        # dora 0（RRのpush-dora-1を満たさない）: RRは共通現物3sへ降りる。
        policy_input = _all_last(PUSH_SCORES, sticks=1)
        self.assertEqual(_rr(policy_input), _tile("3s"))
        expected = _champion_without_riichi(policy_input)
        self.assertNotEqual(expected, _tile("3s"))
        self.assertEqual(_choose(_parameters(), policy_input), expected)
        self.assertEqual(
            _choose(_parameters(rules=AllLastPlacementRules.PUSH_ONLY), policy_input),
            expected,
        )
        self.assertEqual(
            _choose(_parameters(rules=AllLastPlacementRules.FOLD_ONLY), policy_input),
            _rr(policy_input),
        )

    def test_push_without_genbutsu_open_hand_and_short_wall(self) -> None:
        for kwargs in (
            {"riichi_discards": NO_GENBUTSU, "dora": DORA_THREE},
            {"live_wall": 10, "dora": DORA_ONE},
            {"concealed": "45655p3478s9m1z", "own_melds": (HAKU_PON,)},
        ):
            policy_input = _all_last(PUSH_SCORES, sticks=1, **kwargs)
            with self.subTest(kwargs=kwargs), _fixed_value(2000):
                self.assertIs(_analyze(policy_input).stage, AllLastPlacementStage.PUSH)
                self.assertEqual(
                    _choose(_parameters(), policy_input),
                    _champion_without_riichi(policy_input),
                )

    def test_fold_with_genbutsu_overrides_rr_push(self) -> None:
        # dora 1・門前・共通現物あり・残り山40: RRは押し返す。
        policy_input = _all_last(FOLD_SCORES, dora=DORA_ONE, sticks=1)
        self.assertIs(_analyze(policy_input).stage, AllLastPlacementStage.FOLD)
        self.assertNotEqual(_rr(policy_input), _tile("3s"))
        self.assertEqual(_choose(_parameters(), policy_input), _tile("3s"))
        self.assertEqual(
            _choose(_parameters(rules=AllLastPlacementRules.FOLD_ONLY), policy_input),
            _tile("3s"),
        )
        self.assertEqual(
            _choose(_parameters(rules=AllLastPlacementRules.PUSH_ONLY), policy_input),
            _rr(policy_input),
        )

    def test_fold_without_genbutsu_and_high_dora(self) -> None:
        # dora 3（RRのfold-dora-1を満たさない）、共通現物なし: RRはChampionどおり押す。
        policy_input = _all_last(
            (30000, 27000, 50000, 3000),
            riichi_discards=NO_GENBUTSU,
            dora=DORA_THREE,
            sticks=1,
        )
        self.assertIs(_analyze(policy_input).stage, AllLastPlacementStage.FOLD)
        self.assertEqual(_rr(policy_input), _champion(policy_input))
        safest = _minimum_danger(policy_input)
        self.assertNotIn(_rr(policy_input), safest)
        self.assertIn(_choose(_parameters(), policy_input), safest)


class UnchangedTest(unittest.TestCase):
    """新規則が発動しない判断とゲート外では、6候補すべてがRRと完全に一致する。"""

    def _assert_equals_rr(self, policy_input: PolicyInput) -> None:
        expected = _rr(policy_input)
        for parameters in all_last_placement_search_space():
            with self.subTest(parameters=parameters.identity):
                self.assertEqual(_choose(parameters, policy_input), expected)

    def test_modes_without_rule(self) -> None:
        cases = (
            # NORMAL、和了でも着順が変わらず放銃でも落ちない。
            (
                (30000, 10000, 40000, 15000),
                GameSituationMode.NORMAL,
            ),
            # ALL_LAST_TOP_SPEED、放銃しても1着。
            (
                (50000, 20000, 20100, 9900),
                GameSituationMode.ALL_LAST_TOP_SPEED,
            ),
            # ALL_LAST_LAST_VALUE、和了しても4着。
            (
                (5000, 30000, 30100, 34900),
                GameSituationMode.ALL_LAST_LAST_VALUE,
            ),
        )
        for scores, mode in cases:
            for dora in (DORA_ZERO, DORA_ONE):
                for discards in (GENBUTSU_3S, NO_GENBUTSU):
                    policy_input = _all_last(
                        scores, dora=dora, riichi_discards=discards
                    )
                    with self.subTest(mode=mode, dora=dora, discards=discards):
                        self.assertIs(situation_mode(policy_input), mode)
                        self.assertIs(
                            _analyze(policy_input).stage,
                            AllLastPlacementStage.NO_RULE,
                        )
                        self._assert_equals_rr(policy_input)

    def test_outside_the_gate(self) -> None:
        for kwargs in (
            {"round_wind": Wind.EAST, "hand_number": 1},
            {"round_wind": Wind.SOUTH, "hand_number": 3},
            {"riichi_seats": ()},
            {"concealed": "123m45655p34789s1z"},
            {"concealed": "1239m4555p3478s12z"},
        ):
            for dora in (DORA_ZERO, DORA_ONE):
                for scores in (PUSH_SCORES, FOLD_SCORES):
                    policy_input = _all_last(scores, dora=dora, sticks=1, **kwargs)
                    with self.subTest(kwargs=kwargs, dora=dora, scores=scores):
                        self.assertFalse(_analyze(policy_input).gate_reached)
                        self._assert_equals_rr(policy_input)

    def test_rr_is_not_changed_outside_all_last(self) -> None:
        # 東1局・NORMAL: RR自身の押し返し（dora 1、共通現物あり）がそのまま残る。
        policy_input = _all_last(
            PUSH_SCORES, dora=DORA_ONE, round_wind=Wind.EAST, hand_number=1
        )
        self.assertEqual(_rr(policy_input), _champion_without_riichi(policy_input))
        self._assert_equals_rr(policy_input)

    def test_decisions_match_the_analysis(self) -> None:
        """全fixture × 全候補: 発動時だけ上書き、それ以外はRR。"""
        inputs = (
            _all_last(PUSH_SCORES, sticks=1),
            _all_last(PUSH_SCORES, sticks=1, dora=DORA_ONE),
            _all_last(FOLD_SCORES, sticks=1, dora=DORA_ONE),
            _all_last(FOLD_SCORES, sticks=1, riichi_discards=NO_GENBUTSU),
            _all_last((10000, 20000, 25000, 45000), dora=DORA_THREE),
            _all_last((30100, 30000, 25000, 14900), dora=DORA_ONE),
            _all_last((30000, 20000, 30000, 20000)),
        )
        for policy_input in inputs:
            for parameters in all_last_placement_search_space():
                analysis = _analyze(policy_input, parameters.deal_in_points)
                if not analysis.fires(parameters.rules):
                    expected = _rr(policy_input)
                elif analysis.stage is AllLastPlacementStage.PUSH:
                    expected = _champion_without_riichi(policy_input)
                else:
                    expected = None
                with self.subTest(
                    scores=[p.score for p in policy_input.players],
                    parameters=parameters.identity,
                ):
                    chosen = _choose(parameters, policy_input)
                    if expected is None:
                        self.assertIn(chosen, _minimum_danger(policy_input))
                    else:
                        self.assertEqual(chosen, expected)


class InformationBoundaryTest(unittest.TestCase):
    def test_module_imports_only_lisjong(self) -> None:
        tree = ast.parse(inspect.getsource(all_last))
        modules = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        for module in modules:
            self.assertTrue(
                module.split(".")[0] in {"lisjong", "dataclasses", "enum", "fractions"},
                module,
            )

    def test_policy_is_stateless_across_decisions(self) -> None:
        policy = AllLastPlacementRiichiResponsePolicy(_parameters())
        first = _all_last(PUSH_SCORES, sticks=1)
        second = _all_last(FOLD_SCORES, sticks=1, dora=DORA_ONE)
        decisions = [
            policy.choose_action(_decision(item)).tile  # type: ignore[union-attr]
            for item in (first, second, first)
        ]
        self.assertEqual(decisions[0], decisions[2])
        self.assertEqual(decisions[1], _tile("3s"))

    def test_riichi_state_kinds(self) -> None:
        # 宣言中（DECLARED）のリーチ者もリーチ者として扱う。
        policy_input = _all_last(PUSH_SCORES, sticks=1)
        players = list(policy_input.players)
        players[1] = replace(players[1], riichi=RiichiState.DECLARED)
        declared = replace(policy_input, players=tuple(players))
        self.assertEqual(_analyze(declared).rank_deal, ((1, 2),))


if __name__ == "__main__":
    unittest.main()
