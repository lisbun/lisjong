"""#285 他家リーチ者の構造的待ち確率 v2: 特徴・対象席・行集合・選択手順のtest。"""

import ast
import hashlib
import inspect
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from math import log
from pathlib import Path
from unittest import mock

from test_learning_hand_belief_source import (
    A_HANDS,
    A_OWN,
    SEED,
    _player,
    make_decision,
    make_facts,
    write_source,
)
from test_learning_hand_belief_source import (
    tiles as hb_tiles,
)
from test_learning_riichi_deal_in_estimator import policy_input
from test_learning_riichi_deal_in_source import tiles, tt

from lisjong.belief.canonical_axes import tile_type_index
from lisjong.learning import riichi_wait_evaluation as v1_evaluation
from lisjong.learning import riichi_wait_v2_estimator as estimator_module
from lisjong.learning import riichi_wait_v2_evaluation as evaluation
from lisjong.learning.hand_belief_accuracy import Preset
from lisjong.learning.hand_belief_source import label_decisions
from lisjong.learning.riichi_deal_in_estimator import riichi_view, seat_view
from lisjong.learning.riichi_wait_estimator import (
    CLIP_EPSILON,
    wait_feature_table,
)
from lisjong.learning.riichi_wait_v2_estimator import (
    FEATURE_SET,
    LogisticWaitModelV2,
    matagi_ranks,
    riichi_targets,
    target_context,
    urasuji_ranks,
    wait_feature_table_v2,
)
from lisjong.policy_contract.action import DiscardAction
from lisjong.policy_contract.discard import Discard
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.seat import Seat

V2_ONLY = (
    "tedashi_",
    "riichi_count_",
    "observer_riichi",
    "other_riichi_river_contains",
    "dora_near_",
)


def names_of(pi, target, tile):
    return {
        name for name, _ in wait_feature_table_v2(pi, target)[tile_type_index(tt(tile))]
    }


def with_discards(pi, seat, discards):
    """seatの河を[(order, 牌, tsumogiri, called_by)]で置き換える。"""
    players = list(pi.players)
    players[seat] = replace(
        players[seat],
        discards=tuple(
            Discard(
                tile=hb_tiles(spec)[0],
                tsumogiri=tsumogiri,
                order=order,
                called_by=called,
            )
            for order, spec, tsumogiri, called in discards
        ),
    )
    return replace(pi, players=tuple(players))


def with_dora(pi, indicators):
    return replace(
        pi, round=replace(pi.round, dora_indicators=tuple(tiles(indicators)))
    )


class TargetSeatTest(unittest.TestCase):
    def test_targets_are_the_riichi_opponents_of_the_observer(self):
        rivers = {1: [(1, "9p")], 2: [(2, "1p")], 3: [(3, "5z")]}
        self.assertEqual(riichi_targets(policy_input(rivers, riichi=(1,))), (1,))
        self.assertEqual(riichi_targets(policy_input(rivers, riichi=(1, 3))), (1, 3))
        # 観測者のリーチは対象席に入らない
        self.assertEqual(riichi_targets(policy_input(rivers, riichi=(0, 2))), (2,))

    def test_non_target_seats_get_none_not_a_zero_prediction(self):
        pi = policy_input({1: [(1, "9p")], 2: [(2, "1p")]}, riichi=(0, 1))
        model = LogisticWaitModelV2(weights=(("bias", 0.0),))
        for seat in (0, 2, 3):  # 観測者・非リーチの他家
            self.assertIsNone(model.predict(pi, seat))
        predicted = model.predict(pi, 1)
        self.assertEqual(len(predicted), 34)
        with self.assertRaises(ValueError):
            target_context(pi, 2)

    def test_a_malformed_target_seat_fails_closed(self):
        pi = policy_input({1: [(1, "9p")]})
        model = LogisticWaitModelV2(weights=(("bias", 0.0),))
        for seat in (4, -1, "1", 1.0, True, Seat.SEAT_1):
            with self.subTest(seat=seat), self.assertRaises(ValueError):
                model.predict(pi, seat)

    def test_switching_the_target_uses_that_seats_river(self):
        pi = policy_input({1: [(1, "9p")], 2: [(2, "1s")]}, riichi=(1, 2))
        self.assertIn("genbutsu", names_of(pi, 1, "9p"))
        self.assertNotIn("genbutsu", names_of(pi, 1, "1s"))
        self.assertIn("other_riichi_river_contains", names_of(pi, 1, "1s"))
        self.assertIn("genbutsu", names_of(pi, 2, "1s"))
        self.assertIn("other_riichi_river_contains", names_of(pi, 2, "9p"))
        self.assertNotIn("other_riichi_river_contains", names_of(pi, 2, "1s"))

    def test_the_observer_river_is_not_part_of_the_other_riichi_river(self):
        pi = policy_input({0: [(1, "3m")], 1: [(2, "9p")]}, riichi=(0, 1))
        self.assertNotIn("other_riichi_river_contains", names_of(pi, 1, "3m"))
        self.assertEqual(target_context(pi, 1).other_riichi_river, frozenset())


class V1CompatibilityTest(unittest.TestCase):
    def test_seat_view_matches_riichi_view_in_the_v1_scope(self):
        pi = policy_input({1: [(1, "9p"), (5, "2s")], 2: [(2, "1m"), (6, "4m")]})
        self.assertEqual(seat_view(pi, 1), riichi_view(pi))

    def test_v2_keeps_every_v1_feature_unchanged(self):
        pi = with_dora(
            policy_input({1: [(1, "9p"), (5, "2s")], 2: [(2, "1m"), (6, "4m")]}),
            "4m",
        )
        v1 = wait_feature_table(pi)
        v2 = wait_feature_table_v2(pi, 1)
        for old, new in zip(v1, v2):
            kept = tuple(item for item in new if not item[0].startswith(V2_ONLY))
            self.assertEqual(kept, old)

    def test_v2_has_its_own_feature_set(self):
        with self.assertRaises(ValueError):
            LogisticWaitModelV2(weights=(), feature_set="riichi-wait-features-v1")
        with self.assertRaises(ValueError):
            LogisticWaitModelV2(weights=(("bias", 0.0), ("bias", 1.0)))
        self.assertEqual(FEATURE_SET, "riichi-wait-features-v2")


class TedashiTest(unittest.TestCase):
    def context(self, discards):
        pi = with_discards(policy_input({1: [(1, "9p")]}), 1, discards)
        return pi, target_context(pi, 1)

    def test_the_last_hand_cut_ignores_tsumogiri_and_follows_order(self):
        pi, context = self.context(
            [(7, "1m", True, None), (3, "5p", False, None), (5, "7s", False, Seat(2))]
        )
        # 鳴かれた打牌も対象席の手出しに含め、orderが最大の手出しを使う
        self.assertEqual(context.tedashi_last, tt("7s"))
        self.assertEqual(context.tedashi, (tt("5p"), tt("7s")))
        self.assertIn("tedashi_last_same", names_of(pi, 1, "7s"))

    def test_no_hand_cut_is_its_own_category(self):
        pi, context = self.context([(1, "1m", True, None)])
        self.assertIsNone(context.tedashi_last)
        for tile in ("1m", "5z"):
            self.assertIn("tedashi_last_no_tedashi", names_of(pi, 1, tile))

    def test_the_relation_categories_are_exclusive(self):
        pi, _ = self.context([(1, "0p", False, None)])  # 赤5pは5pへfold
        expected = {
            "5p": "same",
            "4p": "adj1",
            "7p": "adj2",
            "2p": "adj3",
            "9p": "same_suit_far",
            "5m": "other",
            "5z": "other",
        }
        for tile, relation in expected.items():
            with self.subTest(tile=tile):
                found = {
                    n for n in names_of(pi, 1, tile) if n.startswith("tedashi_last_")
                }
                self.assertEqual(found, {f"tedashi_last_{relation}"})

    def test_honor_hand_cut_relates_only_by_identity(self):
        pi, _ = self.context([(1, "5z", False, None)])
        self.assertIn("tedashi_last_same", names_of(pi, 1, "5z"))
        self.assertIn("tedashi_last_other", names_of(pi, 1, "6z"))
        self.assertIn("tedashi_last_other", names_of(pi, 1, "5m"))

    def test_matagi_and_urasuji_rank_boundaries(self):
        self.assertEqual(urasuji_ranks(1), {2, 5})
        self.assertEqual(urasuji_ranks(3), {4, 7})
        self.assertEqual(urasuji_ranks(5), {1, 4, 6, 9})
        self.assertEqual(urasuji_ranks(9), {5, 8})
        # 両端が1..9に収まる両面の組だけ: 1・9にはまたぎ筋がない
        self.assertEqual(matagi_ranks(1), frozenset())
        self.assertEqual(matagi_ranks(2), {1, 4})
        self.assertEqual(matagi_ranks(4), {2, 3, 5, 6})
        self.assertEqual(matagi_ranks(9), frozenset())

    def test_matagi_and_urasuji_use_hand_cuts_of_the_same_suit_only(self):
        pi, _ = self.context(
            [(1, "4m", False, None), (2, "1p", True, None), (3, "5z", False, None)]
        )
        self.assertIn("tedashi_matagi", names_of(pi, 1, "2m"))
        self.assertIn("tedashi_urasuji", names_of(pi, 1, "8m"))
        self.assertNotIn("tedashi_matagi", names_of(pi, 1, "2s"))
        # ツモ切りの1pは裏筋・またぎの元にしない
        self.assertNotIn("tedashi_urasuji", names_of(pi, 1, "5p"))
        self.assertNotIn("tedashi_matagi", names_of(pi, 1, "3p"))


class ContextFeatureTest(unittest.TestCase):
    def test_dora_near_uses_the_real_dora_of_the_same_suit(self):
        pi = with_dora(policy_input({1: [(1, "9p")]}), "9m3m")  # 実ドラは1mと4m
        self.assertIn("dora", names_of(pi, 1, "4m"))
        self.assertFalse(any(n.startswith("dora_near") for n in names_of(pi, 1, "4m")))
        self.assertIn("dora_near_1", names_of(pi, 1, "2m"))  # 1mと4mの近い方
        self.assertIn("dora_near_2", names_of(pi, 1, "6m"))
        self.assertFalse(any(n.startswith("dora_near") for n in names_of(pi, 1, "8m")))
        self.assertFalse(any(n.startswith("dora_near") for n in names_of(pi, 1, "2p")))

    def test_honors_have_no_dora_distance_and_red_fives_add_no_dora(self):
        red = [(1, "0m", False, None)]
        pi = with_dora(with_discards(policy_input({1: [(1, "9p")]}), 1, red), "4z")
        self.assertIn("dora", names_of(pi, 1, "1z"))  # 表示牌の北 → 実ドラは東
        self.assertFalse(any(n.startswith("dora_near") for n in names_of(pi, 1, "2z")))
        no_dora = with_discards(policy_input({1: [(1, "9p")]}), 1, red)
        for tile in ("4m", "5m", "6m"):
            self.assertFalse(
                any(n.startswith("dora") for n in names_of(no_dora, 1, tile))
            )

    def test_riichi_count_and_observer_riichi(self):
        rivers = {1: [(1, "9p")], 2: [(2, "1p")], 3: [(3, "5z")]}
        cases = (((1,), 1, False), ((0, 1), 1, True), ((1, 2, 3), 3, False))
        for riichi, count, observer in cases:
            with self.subTest(riichi=riichi):
                names = names_of(policy_input(rivers, riichi=riichi), 1, "5m")
                self.assertIn(f"riichi_count_{count}", names)
                self.assertEqual("observer_riichi" in names, observer)

    def test_river_features_never_force_a_zero_probability(self):
        pi = policy_input(
            {0: [(1, "9p")], 1: [(2, "9p"), (4, "1s")], 2: [(3, "1s")]},
            riichi=(0, 1, 2),
        )
        weights = tuple(
            (name, -1e6)
            for name in (
                "genbutsu",
                "other_riichi_river_contains",
                "passed_since_riichi_discard",
                "tedashi_last_same",
            )
        )
        model = LogisticWaitModelV2(weights=(("bias", 0.0), *weights))
        for target in (1, 2):
            for tile, p in model.predict(pi, target).items():
                with self.subTest(target=target, tile=tile):
                    self.assertGreaterEqual(p, CLIP_EPSILON)
                    self.assertLessEqual(p, 1.0 - CLIP_EPSILON)


class InferenceBoundaryTest(unittest.TestCase):
    def test_the_estimator_never_imports_label_or_truth_modules(self):
        tree = ast.parse(inspect.getsource(estimator_module))
        imported = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        for name in imported:
            self.assertFalse(
                any(
                    part in name
                    for part in (
                        "source",
                        "evaluation",
                        "accuracy",
                        "ground_truth",
                        "lisjong_arena",
                    )
                ),
                name,
            )

    def test_predict_takes_only_the_policy_input_and_the_target_seat(self):
        self.assertEqual(
            list(inspect.signature(LogisticWaitModelV2.predict).parameters),
            ["self", "policy_input", "target_seat"],
        )


# --- 行集合 -----------------------------------------------------------------

SECOND_RIICHI_HAND = ("123p456p789s22z33z", ())  # 2z・3zのシャンポン


def players(*, observer_riichi=False, second_riichi=False):
    riichi = RiichiState.ACCEPTED
    return (
        _player(riichi if observer_riichi else RiichiState.NONE),
        _player(
            riichi,
            discards=((hb_tiles("9p")[0], None), (hb_tiles("5z")[0], Seat.SEAT_2)),
        ),
        _player(
            riichi if second_riichi else RiichiState.NONE,
            discards=((hb_tiles("2s")[0], None),),
        ),
        _player(melds=A_HANDS[3][1]),
    )


HANDS = {1: A_HANDS[1], 2: SECOND_RIICHI_HAND, 3: A_HANDS[3]}


def labelled(sequence, own=A_OWN, *, legal=None, seed=SEED, **state):
    decision = make_decision(sequence, own, players(**state), legal=legal)
    decision = replace(decision, key=replace(decision.key, seed=seed))
    facts = make_facts(sequence, HANDS)
    facts = replace(facts, key=replace(facts.key, seed=seed))
    return label_decisions([decision], [facts])[0]


def one_candidate():
    return (DiscardAction(actor=Seat(0), tile=hb_tiles("2p")[0], tsumogiri=False),)


class RowGroupTest(unittest.TestCase):
    def groups(self, row):
        return [
            (r.episode[1], r.group, r.subgroup) for r in evaluation.build_rows([row])
        ]

    def test_a1_is_exactly_the_s1_scope(self):
        self.assertEqual(self.groups(labelled(20)), [(1, "A1", None)])

    def test_a1_keeps_the_candidate_condition_and_such_rows_are_not_a2(self):
        self.assertEqual(self.groups(labelled(20, legal=one_candidate())), [])

    def test_a2_with_two_riichi_opponents_has_one_row_per_target(self):
        self.assertEqual(
            self.groups(labelled(20, second_riichi=True)),
            [(1, "A2", "a_others2plus"), (2, "A2", "a_others2plus")],
        )

    def test_a2_with_an_observer_in_riichi_has_no_candidate_condition(self):
        self.assertEqual(
            self.groups(labelled(20, legal=one_candidate(), observer_riichi=True)),
            [(1, "A2", "b_observer_others1")],
        )
        self.assertEqual(
            self.groups(labelled(20, observer_riichi=True, second_riichi=True)),
            [(1, "A2", "c_observer_others2plus"), (2, "A2", "c_observer_others2plus")],
        )

    def test_a_non_discard_selection_is_neither_group(self):
        row = labelled(20, second_riichi=True)
        decision = replace(row.decision, selected_action=mock.sentinel.pass_action)
        self.assertEqual(self.groups(replace(row, decision=decision)), [])

    def test_each_row_carries_the_truth_of_its_own_target(self):
        row = labelled(20, second_riichi=True)
        built = {r.episode[1]: r for r in evaluation.build_rows([row])}
        for opponent in row.opponents:
            if opponent.seat in built:
                expected = tuple(
                    value == evaluation.SCALE
                    for value in opponent.truth.wait_probability_raw
                )
                self.assertEqual(built[opponent.seat].labels, expected)
        self.assertNotEqual(built[1].labels, built[2].labels)
        # シャンポン（2z・3z）は対象席2のrowだけで正例
        index = tile_type_index(tt("2z"))
        self.assertTrue(built[2].labels[index])
        self.assertFalse(built[1].labels[index])

    def test_swapping_hidden_truths_changes_only_the_labels(self):
        row = labelled(20, second_riichi=True)
        truths = {o.seat: o for o in row.opponents}
        swapped = replace(
            row,
            opponents=tuple(
                replace(o, truth=truths[{1: 2, 2: 1}.get(o.seat, o.seat)].truth)
                for o in row.opponents
            ),
        )
        before = {r.episode[1]: r for r in evaluation.build_rows([row])}
        after = {r.episode[1]: r for r in evaluation.build_rows([swapped])}
        for seat in (1, 2):
            self.assertEqual(after[seat].table, before[seat].table)
        self.assertEqual(after[1].labels, before[2].labels)
        self.assertEqual(after[2].labels, before[1].labels)

    def test_a_missing_target_truth_fails_closed(self):
        row = labelled(20, second_riichi=True)
        row = replace(row, opponents=tuple(o for o in row.opponents if o.seat != 2))
        with self.assertRaises(evaluation.RiichiWaitV2Error):
            evaluation.build_rows([row])


def synthetic(seed, instance, target, group, label=False, subgroup=None):
    table = ((("bias", 1.0),),) * 34
    labels = (label,) + (False,) * 33
    return evaluation.V2Row(
        seed=seed,
        episode=(instance, target),
        group=group,
        subgroup=subgroup,
        table=table,
        labels=labels,
    )


class WeightAndLossTest(unittest.TestCase):
    def test_training_weight_is_pooled_over_both_groups_per_episode(self):
        rows = [
            synthetic(1, 0, 1, "A1"),
            synthetic(1, 0, 1, "A2"),
            synthetic(1, 0, 2, "A2"),
            synthetic(2, 0, 1, "A1"),
        ]
        self.assertEqual(evaluation.episode_weights(rows), [0.5, 0.5, 1.0, 1.0])

    def test_group_loss_is_tile_then_row_then_episode_macro(self):
        # bias 0（p=0.5）、特徴xがあればp=0.75
        model = LogisticWaitModelV2(weights=(("bias", 0.0), ("x", log(3.0))))
        marked = replace(
            synthetic(1, 0, 1, "A1", label=True),
            table=((("bias", 1.0), ("x", 1.0)),) + ((("bias", 1.0),),) * 33,
        )
        rows = [marked, synthetic(1, 0, 1, "A1"), synthetic(2, 0, 1, "A1")]
        first = (-log(0.75) + 33 * log(2.0)) / 34
        episode_1 = (first + log(2.0)) / 2
        expected = (episode_1 + log(2.0)) / 2
        self.assertAlmostEqual(evaluation.group_log_loss(model, rows), expected)
        # 行の単純平均（micro）とは異なる値になる
        self.assertNotAlmostEqual(expected, (first + 2 * log(2.0)) / 3)
        with self.assertRaises(evaluation.RiichiWaitV2Stop):
            evaluation.group_log_loss(model, [])


def support_rows(hanchan, episodes_per_hanchan, group):
    return [
        synthetic(seed, instance, 1, group)
        for seed in range(hanchan)
        for instance in range(episodes_per_hanchan)
    ]


class SupportGateTest(unittest.TestCase):
    def setUp(self):
        self.train = support_rows(1, 1, "A1") + support_rows(1, 1, "A2")

    def test_the_minimum_support_is_ten_hanchan_and_thirty_episodes(self):
        self.assertEqual(
            (evaluation.VALID_MIN_HANCHAN, evaluation.VALID_MIN_EPISODES), (10, 30)
        )
        valid = support_rows(10, 3, "A1") + support_rows(10, 3, "A2")
        evaluation.check_support(self.train, valid)

    def test_a_short_valid_group_stops_the_selection(self):
        enough = support_rows(10, 3, "A1")
        for short in (support_rows(9, 4, "A2"), support_rows(10, 2, "A2"), []):
            with self.subTest(rows=len(short)):
                with self.assertRaises(evaluation.RiichiWaitV2Stop):
                    evaluation.check_support(self.train, enough + short)

    def test_a_train_without_a_group_stops_the_selection(self):
        valid = support_rows(10, 3, "A1") + support_rows(10, 3, "A2")
        with self.assertRaises(evaluation.RiichiWaitV2Stop):
            evaluation.check_support(support_rows(1, 1, "A1"), valid)


class SelectionRuleTest(unittest.TestCase):
    def run_grid(self, losses):
        valid = [synthetic(1, 0, 1, "A1"), synthetic(1, 0, 2, "A2")]

        def fake_loss(model, rows):
            return losses[model.weights[0][1]][rows[0].group]

        def fake_fit(tile_rows, l2):
            return LogisticWaitModelV2(weights=(("bias", l2),))

        with (
            mock.patch.object(evaluation, "fit", fake_fit),
            mock.patch.object(evaluation, "group_log_loss", fake_loss),
        ):
            return evaluation.choose_l2([], valid)

    def test_the_objective_is_the_equal_weight_mean_of_both_groups(self):
        losses = {l2: {"A1": 1.0, "A2": 1.0} for l2 in evaluation.L2_GRID}
        losses[0.1] = {"A1": 0.1, "A2": 2.0}  # A1だけ最良: 平均1.05
        losses[10.0] = {"A1": 0.6, "A2": 0.6}  # 平均0.6で最良
        chosen, _, grid = self.run_grid(losses)
        self.assertEqual(chosen, 10.0)
        self.assertEqual([entry["l2"] for entry in grid], list(evaluation.L2_GRID))
        self.assertAlmostEqual(grid[1]["objective"], 1.05)

    def test_a_tie_picks_the_smaller_l2(self):
        losses = {l2: {"A1": 1.0, "A2": 1.0} for l2 in evaluation.L2_GRID}
        losses[1.0] = losses[100.0] = {"A1": 0.5, "A2": 0.5}
        self.assertEqual(self.run_grid(losses)[0], 1.0)

    def test_a_non_finite_loss_stops_the_selection(self):
        losses = {l2: {"A1": 1.0, "A2": 1.0} for l2 in evaluation.L2_GRID}
        losses[1.0] = {"A1": float("inf"), "A2": 1.0}
        with self.assertRaises(evaluation.RiichiWaitV2Stop):
            self.run_grid(losses)

    def test_the_fit_reproduces_the_pooled_base_rate(self):
        rows = [synthetic(s, 0, 1, "A1", label=s % 4 == 0) for s in range(40)]
        model = evaluation.fit(list(evaluation.training_rows(rows)), 0.01)
        rate = sum(sum(r.labels) for r in rows) / (34 * len(rows))
        self.assertAlmostEqual(model.predict_table(rows[0].table)[0], rate, places=3)


def labelled_row(seed, instance, target, group, positives=()):
    labels = tuple(index in positives for index in range(34))
    return replace(synthetic(seed, instance, target, group), labels=labels)


class A2BaselineTest(unittest.TestCase):
    def test_hand_computed_prevalence_with_a2_episode_weights(self):
        rows = [
            labelled_row(1, 0, 1, "A2", positives={0}),  # 重み0.5
            labelled_row(1, 0, 1, "A2"),  # 重み0.5
            labelled_row(2, 0, 1, "A2", positives={0, 1}),  # 重み1
        ]
        p = evaluation.fit_a2_prevalence(rows)
        self.assertEqual(len(p), 34)
        self.assertAlmostEqual(p[0], (1.5 + 0.5) / (2 + 1))
        self.assertAlmostEqual(p[1], (1.0 + 0.5) / (2 + 1))
        for value in p[2:]:
            self.assertAlmostEqual(value, 0.5 / 3)

    def test_a1_rows_are_excluded_and_do_not_share_the_a2_weight(self):
        a2 = [
            labelled_row(1, 0, 1, "A2", positives={0}),
            labelled_row(2, 0, 1, "A2"),
        ]
        expected = evaluation.fit_a2_prevalence(a2)
        # A1の行（同じエピソードを含む、正例の多い行）を混ぜても値は変わらない
        a1 = [
            labelled_row(1, 0, 1, "A1", positives=set(range(34))),
            labelled_row(3, 0, 1, "A1", positives={5}),
        ]
        self.assertEqual(evaluation.fit_a2_prevalence(a1 + a2 + a1), expected)
        # A2内の重みは各エピソード1（A1と等分しない）
        self.assertAlmostEqual(expected[0], (1.0 + 0.5) / (2 + 1))

    def test_jeffreys_keeps_the_endpoints_inside_zero_and_one(self):
        rows = [labelled_row(s, 0, 1, "A2", positives={0}) for s in range(3)]
        p = evaluation.fit_a2_prevalence(rows)
        self.assertAlmostEqual(p[0], 3.5 / 4)
        self.assertAlmostEqual(p[1], 0.5 / 4)
        self.assertTrue(all(0.0 < value < 1.0 for value in p))

    def test_no_a2_train_row_stops(self):
        with self.assertRaises(evaluation.RiichiWaitV2Stop):
            evaluation.fit_a2_prevalence([])
        with self.assertRaises(evaluation.RiichiWaitV2Stop):
            evaluation.fit_a2_prevalence([labelled_row(1, 0, 1, "A1")])

    def test_a_row_without_34_labels_fails_closed(self):
        row = replace(labelled_row(1, 0, 1, "A2"), labels=(False,) * 33)
        with self.assertRaises(evaluation.RiichiWaitV2Error):
            evaluation.fit_a2_prevalence([row])


def frozen_245_selection(path):
    """#245 v1の固定条件を満たす最小のselection文書（合成）。"""
    document = {
        "schema": v1_evaluation.SELECTION_SCHEMA,
        "feature_set": "riichi-wait-features-v1",
        "clip_epsilon": CLIP_EPSILON,
        "bootstrap": {
            "resamples": v1_evaluation.BOOTSTRAP_RESAMPLES,
            "seed": v1_evaluation.BOOTSTRAP_SEED,
        },
        "l2_grid": [{"l2": l2, "valid_log_loss": 0.1} for l2 in v1_evaluation.L2_GRID],
        "chosen_l2": 1.0,
        "models": {
            "baseline1_prevalence": {"probabilities": [0.1] * 34},
            "baseline2_classical_platt": {"intercept": 0.0, "slope": 0.0},
            "estimator_logistic": {
                "feature_set": "riichi-wait-features-v1",
                "weights": {"bias": -2.0},
            },
        },
        "used_seeds": {"train": [1], "valid": [2], "test": []},
        "source_manifest": {"sha256": "0" * 64},
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SelectDriverTest(unittest.TestCase):
    """合成sourceで登録identityを固定し、その後の改変・欠落・失敗を確かめる。"""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.source = self.root / "unit"
        self.source.mkdir()
        rows = [
            labelled(20, seed=SEED),
            labelled(30, seed=SEED, second_riichi=True),
            labelled(20, seed=SEED + 1),
            labelled(30, seed=SEED + 1, observer_riichi=True, legal=one_candidate()),
            labelled(20, seed=SEED + 2),
        ]
        write_source(
            self.source,
            [r.decision for r in rows],
            [make_facts_of(r) for r in rows],
            splits={"train": [SEED], "valid": [SEED + 1], "test": [SEED + 2]},
        )
        (self.source / "coverage.json").write_text('{"coverage": "synthetic"}')
        # 登録値は、改変前のfixtureに対してここで一度だけ固定する
        self.registered = (
            (sha(self.source / "manifest.json"), sha(self.source / "coverage.json")),
        )
        self.selection_245 = self.root / "selection-245.json"
        self.selection_245_sha256 = frozen_245_selection(self.selection_245)
        self.preset = Preset(
            preset_id="test",
            version=1,
            purpose="development-baseline",
            train=(str(SEED),),
            valid=(str(SEED + 1),),
            eval=(str(SEED + 2),),
        )

    def tearDown(self):
        self.directory.cleanup()

    def select(self, output, *, sources=None, selection=None, revision="d" * 40):
        with (
            mock.patch.object(evaluation, "PRESET_257", self.preset),
            mock.patch.object(evaluation, "REGISTERED_257_UNITS", self.registered),
            mock.patch.object(
                evaluation, "SELECTION_245_SHA256", self.selection_245_sha256
            ),
            mock.patch.object(evaluation, "VALID_MIN_HANCHAN", 1),
            mock.patch.object(evaluation, "VALID_MIN_EPISODES", 1),
        ):
            return evaluation.select(
                [self.source] if sources is None else sources,
                output,
                selection_245=self.selection_245 if selection is None else selection,
                lisjong_revision=revision,
            )

    def assert_stops_before_labels(self, error=Exception, **kwargs):
        output = self.root / "never.json"
        with (
            mock.patch.object(evaluation, "read_labelled_source") as read,
            mock.patch.object(evaluation, "fit") as fit,
            self.assertRaises(error),
        ):
            self.select(output, **kwargs)
        read.assert_not_called()
        fit.assert_not_called()
        self.assertFalse(output.exists())

    def test_select_records_the_checked_identity_and_never_overwrites(self):
        output = self.root / "selection.json"
        document = self.select(output)
        stored = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(stored, json.loads(json.dumps(document)))
        self.assertEqual(stored["feature_set"], FEATURE_SET)
        self.assertIn(stored["chosen_l2"], evaluation.L2_GRID)
        self.assertEqual(
            stored["registered_units"],
            [
                {
                    "manifest_sha256": self.registered[0][0],
                    "coverage_sha256": self.registered[0][1],
                }
            ],
        )
        self.assertEqual(stored["selection_245_sha256"], self.selection_245_sha256)
        self.assertEqual(stored["lisjong_revision_declared"], "d" * 40)
        self.assertEqual(stored["support"]["train"]["A2"]["rows"], 2)
        self.assertEqual(stored["support"]["valid"]["A2"]["rows"], 1)
        self.assertNotIn("test", stored["support"])  # dev-evalの行は作らない
        self.assertEqual(stored["feature_names"][0], "bias")
        self.assertEqual(stored["schema"], "lisjong-riichi-wait-v2-selection-v2")
        baseline = stored["a2_baseline"]
        self.assertEqual(
            {k: v for k, v in baseline.items() if k != "probabilities"},
            evaluation.A2_BASELINE_SPEC,
        )
        self.assertEqual(len(baseline["probabilities"]), 34)
        self.assertTrue(all(0.0 < p < 1.0 for p in baseline["probabilities"]))
        before = output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.select(output)
        self.assertEqual(output.read_bytes(), before)

    def test_the_a2_baseline_is_fit_on_train_rows_only(self):
        real_split = evaluation._split_rows
        seen = {}

        def splits(sources, *, flip_valid=False):
            rows = real_split(sources)
            seen["train"] = rows["train"]
            if flip_valid:
                rows["valid"] = [
                    replace(r, labels=tuple(not x for x in r.labels))
                    for r in rows["valid"]
                ]
            return rows

        documents = []
        for flip in (False, True):
            with mock.patch.object(
                evaluation,
                "_split_rows",
                lambda s, flip=flip: splits(s, flip_valid=flip),
            ):
                documents.append(self.select(self.root / f"selection-{flip}.json"))
        train_seeds = {row.seed for row in seen["train"]}
        self.assertEqual(train_seeds, {SEED})
        expected = list(evaluation.fit_a2_prevalence(seen["train"]))
        # validを変えると選択の値は変わるが、baselineはtrainだけで決まる
        self.assertNotEqual(documents[0]["l2_grid"], documents[1]["l2_grid"])
        for document in documents:
            self.assertEqual(document["a2_baseline"]["probabilities"], expected)

    def test_a_missing_or_changed_coverage_stops_before_labels(self):
        coverage = self.source / "coverage.json"
        coverage.write_text('{"coverage": "replaced"}')
        self.assert_stops_before_labels(evaluation.RiichiWaitV2Error)
        coverage.unlink()
        self.assert_stops_before_labels(evaluation.RiichiWaitV2Error)

    def test_an_unregistered_manifest_or_unit_count_stops_before_labels(self):
        other = self.root / "other"
        shutil.copytree(self.source, other)
        manifest = other / "manifest.json"
        manifest.write_text(manifest.read_text(encoding="utf-8") + " ")
        self.assert_stops_before_labels(evaluation.RiichiWaitV2Error, sources=[other])
        self.assert_stops_before_labels(evaluation.RiichiWaitV2Error, sources=[])
        self.assert_stops_before_labels(
            evaluation.RiichiWaitV2Error, sources=[self.source, self.source]
        )

    def test_a_missing_or_changed_245_selection_stops_before_labels(self):
        self.assert_stops_before_labels(selection=self.root / "absent.json")
        changed = self.root / "changed-245.json"
        changed.write_bytes(self.selection_245.read_bytes() + b" ")
        self.assert_stops_before_labels(ValueError, selection=changed)

    def test_a_malformed_revision_stops_before_labels(self):
        self.assert_stops_before_labels(evaluation.RiichiWaitV2Error, revision="abc")

    def test_a_non_finite_coefficient_stops_without_output(self):
        output = self.root / "selection.json"
        with (
            mock.patch.object(
                evaluation, "fit_logistic", lambda *a: [float("inf")] * a[1]
            ),
            self.assertRaises(evaluation.RiichiWaitV2Stop),
        ):
            self.select(output)
        self.assertFalse(output.exists())

    def test_a_serialization_failure_leaves_no_output(self):
        output = self.root / "selection.json"
        with (
            mock.patch.object(
                evaluation, "canonical_json_text", side_effect=ValueError("nan")
            ),
            self.assertRaises(ValueError),
        ):
            self.select(output)
        self.assertFalse(output.exists())

    def test_write_or_close_failures_remove_only_its_own_file(self):
        real_open = Path.open
        cases = {
            "write": (True, False),  # writeが失敗、closeは成功
            "close": (False, True),  # writeは成功、close（flush）で失敗
            "write_and_close": (True, True),
        }
        for name, (fail_write, fail_close) in cases.items():
            with self.subTest(case=name):
                output = self.root / f"selection-{name}.json"

                class Failing:
                    def __init__(self, stream):
                        self.stream = stream

                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        self.close()

                    def write(self, text):
                        self.stream.write(text[:10])
                        if fail_write:
                            raise OSError(28, "No space left on device")

                    def close(self):
                        # 実際に閉じてから失敗を注入する（Windowsでも削除できる）
                        self.stream.close()
                        if fail_close:
                            raise OSError(28, "flush failed on close")

                def failing_open(path, *args, output=output, **kwargs):
                    stream = real_open(path, *args, **kwargs)
                    return Failing(stream) if path == output else stream

                with (
                    mock.patch.object(Path, "open", failing_open),
                    self.assertRaises(OSError),
                ):
                    self.select(output)
                self.assertFalse(output.exists())

    def test_an_existing_file_is_refused_and_kept(self):
        output = self.root / "selection.json"
        output.write_text("existing")
        with self.assertRaises(FileExistsError):
            evaluation.write_new_text(output, "new")
        self.assertEqual(output.read_text(), "existing")


def make_facts_of(row):
    facts = make_facts(row.decision.key.sequence, HANDS)
    return replace(facts, key=row.decision.key)


if __name__ == "__main__":
    unittest.main()
