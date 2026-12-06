"""#285 v2 formal test: 入力の照合・群ごとの比較・判定・write-onceのtest（合成source）。"""

import json
import tempfile
import unittest
from dataclasses import replace
from math import log
from pathlib import Path
from unittest import mock

from test_learning_hand_belief_source import SEED, write_source
from test_learning_riichi_wait_v2 import (
    frozen_245_selection,
    labelled,
    make_facts_of,
    one_candidate,
    sha,
)

from lisjong.learning import riichi_wait_v2_formal as formal
from lisjong.learning.hand_belief_accuracy import load_245_model
from lisjong.learning.riichi_wait_evaluation import L2_GRID
from lisjong.learning.riichi_wait_v2_estimator import CLIP_EPSILON, FEATURE_SET
from lisjong.learning.riichi_wait_v2_evaluation import (
    A2_BASELINE_SPEC,
    SELECTION_SCHEMA,
    RiichiWaitV2Error,
    V2Row,
)

PRODUCER = {
    "arena_revision": "a" * 40,
    "lisjong_revision": "b" * 40,
    "lisjong_engine_revision": "c" * 40,
    "policy": "MinimalPolicy",
}
TEST = (SEED + 10, SEED + 11)


def selection_document(**changes):
    document = {
        "schema": SELECTION_SCHEMA,
        "feature_set": FEATURE_SET,
        "clip_epsilon": CLIP_EPSILON,
        "l2_grid": [{"l2": l2} for l2 in L2_GRID],
        "chosen_l2": 0.01,
        "model": {
            "feature_set": FEATURE_SET,
            "weights": {"bias": -2.5, "genbutsu": -1.0},
        },
        "a2_baseline": {**A2_BASELINE_SPEC, "probabilities": [0.05] * 34},
        "split_preset": {"train": [SEED], "valid": [SEED + 1], "eval": [SEED + 2]},
        "population": {"producer": {**PRODUCER, "arena_revision": "e" * 40}},
    }
    return document | changes


class FormalFixture(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.units = []
        for index, seed in enumerate(TEST):
            unit = self.root / f"unit-{index}"
            unit.mkdir()
            rows = [
                labelled(20, seed=seed),
                labelled(30, seed=seed, second_riichi=True),
                labelled(40, seed=seed, observer_riichi=True, legal=one_candidate()),
            ]
            write_source(
                unit,
                [r.decision for r in rows],
                [make_facts_of(r) for r in rows],
                splits={"train": [], "valid": [], "test": [seed]},
            )
            (unit / "coverage.json").write_text(f'{{"unit": {index}}}')
            self.units.append(unit)
        # 登録値は改変前のfixtureに対してここで一度だけ固定する
        self.registered = [
            (sha(unit / "manifest.json"), sha(unit / "coverage.json"))
            for unit in self.units
        ]
        self.selection = self.root / "selection.json"
        self.selection.write_text(json.dumps(selection_document()), encoding="utf-8")
        self.selection_sha256 = sha(self.selection)
        self.selection_245 = self.root / "selection-245.json"
        self.selection_245_sha256 = frozen_245_selection(self.selection_245)
        self.producer = self.root / "producer.json"
        self.producer.write_text(json.dumps(PRODUCER), encoding="utf-8")
        self.producer_sha256 = sha(self.producer)

    def tearDown(self):
        self.directory.cleanup()

    def _run_with_seeds(self, output, seeds):
        with (
            mock.patch.object(formal, "SELECTION_V2_SHA256", self.selection_sha256),
            mock.patch.object(
                formal, "SELECTION_245_SHA256", self.selection_245_sha256
            ),
            mock.patch.object(formal, "TEST_SEEDS", seeds),
        ):
            return formal.run_test(
                self.units,
                output,
                selection=self.selection,
                selection_245=self.selection_245,
                test_producer=self.producer,
                test_producer_sha256=self.producer_sha256,
                units=self.registered,
                code_revision="d" * 40,
            )

    def run_test(self, output, *, hold=(1, 1), **changes):
        arguments = {
            "selection": self.selection,
            "selection_245": self.selection_245,
            "test_producer": self.producer,
            "test_producer_sha256": self.producer_sha256,
            "units": self.registered,
            "code_revision": "d" * 40,
        } | changes
        sources = arguments.pop("sources", self.units)
        with (
            mock.patch.object(formal, "SELECTION_V2_SHA256", self.selection_sha256),
            mock.patch.object(
                formal, "SELECTION_245_SHA256", self.selection_245_sha256
            ),
            mock.patch.object(formal, "TEST_SEEDS", TEST),
            mock.patch.object(formal, "HOLD_MIN_HANCHAN", hold[0]),
            mock.patch.object(formal, "HOLD_MIN_EPISODES", hold[1]),
        ):
            return formal.run_test(sources, output, **arguments)


class ProtocolTest(unittest.TestCase):
    def test_the_fixed_protocol_values(self):
        self.assertEqual(formal.TEST_SEEDS, tuple(range(941000, 941200)))
        self.assertEqual(formal.SELECTION_V2_SHA256[:8], "f03f9f8f")
        self.assertEqual(
            (formal.BOOTSTRAP_RESAMPLES, formal.BOOTSTRAP_SEED), (2000, 245)
        )
        self.assertEqual((formal.HOLD_MIN_HANCHAN, formal.HOLD_MIN_EPISODES), (50, 100))
        self.assertEqual(formal.UNIT_COUNT, 2)


class RunTest(FormalFixture):
    def test_a_run_judges_each_group_and_never_overwrites(self):
        output = self.root / "result.json"
        document = self.run_test(output)
        stored = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(stored, json.loads(json.dumps(document)))
        self.assertEqual(set(stored["verdicts"]), {"A1", "A2"})
        for group, value in stored["groups"].items():
            with self.subTest(group=group):
                self.assertIn(value["verdict"], ("PASS", "NOT-ESTABLISHED"))
                delta = value["delta"]["log_loss"]
                self.assertEqual(delta["resamples"], 2000)
                self.assertAlmostEqual(
                    delta["point"],
                    value["candidate"]["log_loss"]
                    - value["reference_metrics"]["log_loss"],
                )
                self.assertEqual(value["verdict"] == "PASS", delta["high_97.5"] < 0.0)
                self.assertEqual(value["support"]["hanchan"], 2)
        self.assertEqual(
            stored["joint_pass"],
            all(v == "PASS" for v in stored["verdicts"].values()),
        )
        self.assertEqual(
            stored["groups"]["A2"]["subgroup_support"]["b_observer_others1"]["rows"],
            2,
        )
        self.assertEqual(
            stored["units"],
            [{"manifest_sha256": m, "coverage_sha256": c} for m, c in self.registered],
        )
        self.assertEqual(
            stored["producer_registration"]["differing_revision_fields"],
            ["arena_revision"],
        )
        before = output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_test(output)
        self.assertEqual(output.read_bytes(), before)

    def test_short_positive_support_is_excluded_without_an_interval(self):
        document = self.run_test(self.root / "result.json", hold=(50, 100))
        for group in ("A1", "A2"):
            self.assertEqual(document["groups"][group]["verdict"], "EXCLUDED")
            self.assertNotIn("delta", document["groups"][group])
        self.assertFalse(document["joint_pass"])

    def test_references_are_the_frozen_v1_and_the_frozen_a2_baseline(self):
        with mock.patch.object(formal, "SELECTION_V2_SHA256", self.selection_sha256):
            frozen = formal.load_selection(self.selection)
        v1 = load_245_model(self.selection_245, self.selection_245_sha256)
        rows = formal.scored_rows(
            [labelled(20), labelled(30, second_riichi=True)], frozen, v1
        )
        (a1,) = rows["A1"]
        expected = v1.predict(labelled(20).decision.policy_input)
        self.assertEqual(a1.reference, tuple(expected[t] for t in formal.TILE_TYPES))
        self.assertEqual(a1.candidate, frozen.model.predict_table(a1.row.table))
        self.assertEqual(len(rows["A2"]), 2)
        for scored in rows["A2"]:
            self.assertEqual(scored.reference, (0.05,) * 34)


class CommandLineTest(FormalFixture):
    def test_the_test_command_writes_the_result(self):
        output = self.root / "result.json"
        argv = ["test", "--selection", str(self.selection)]
        argv += ["--selection-245", str(self.selection_245)]
        argv += ["--test-producer", str(self.producer)]
        argv += ["--test-producer-sha256", self.producer_sha256]
        for manifest, coverage in self.registered:
            argv += ["--unit-sha256", f"{manifest}:{coverage}"]
        argv += ["--code-revision", "d" * 40, "--output", str(output)]
        argv += [str(unit) for unit in self.units]
        with (
            mock.patch.object(formal, "SELECTION_V2_SHA256", self.selection_sha256),
            mock.patch.object(
                formal, "SELECTION_245_SHA256", self.selection_245_sha256
            ),
            mock.patch.object(formal, "TEST_SEEDS", TEST),
            mock.patch.object(formal, "HOLD_MIN_HANCHAN", 1),
            mock.patch.object(formal, "HOLD_MIN_EPISODES", 1),
            mock.patch("sys.stdout"),
        ):
            self.assertEqual(formal.main(argv), 0)
        stored = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(stored["code_revision_declared"], "d" * 40)

    def test_a_malformed_unit_identity_is_rejected(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            formal.main(["test", "--unit-sha256", "abc", "x"])


class IdentityGateTest(FormalFixture):
    def assert_stops_before_labels(self, error=RiichiWaitV2Error, **changes):
        output = self.root / "never.json"
        with (
            mock.patch.object(formal, "read_labelled_source") as read,
            self.assertRaises(error),
        ):
            self.run_test(output, **changes)
        read.assert_not_called()
        self.assertFalse(output.exists())

    def test_a_changed_selection_stops(self):
        changed = self.root / "changed.json"
        changed.write_bytes(self.selection.read_bytes() + b" ")
        self.assert_stops_before_labels(selection=changed)

    def test_a_changed_245_selection_stops(self):
        changed = self.root / "changed-245.json"
        changed.write_bytes(self.selection_245.read_bytes() + b" ")
        self.assert_stops_before_labels(ValueError, selection_245=changed)

    def test_an_unregistered_unit_or_unit_count_stops(self):
        (self.units[1] / "coverage.json").write_text("{}")
        self.assert_stops_before_labels()
        self.assert_stops_before_labels(units=self.registered[:1])
        self.assert_stops_before_labels(sources=self.units[:1])

    def test_an_unregistered_producer_stops(self):
        self.assert_stops_before_labels(ValueError, test_producer_sha256="0" * 64)
        other = self.root / "other-producer.json"
        other.write_text(json.dumps(PRODUCER | {"policy": "ShantenPolicy"}))
        self.assert_stops_before_labels(
            ValueError, test_producer=other, test_producer_sha256=sha(other)
        )

    def test_test_seeds_used_by_the_selection_stop(self):
        overlapping = selection_document(
            split_preset={"train": [TEST[0]], "valid": [], "eval": []}
        )
        self.selection.write_text(json.dumps(overlapping), encoding="utf-8")
        self.selection_sha256 = sha(self.selection)
        self.assert_stops_before_labels()

    def test_seeds_other_than_the_fixed_test_range_stop(self):
        output = self.root / "never.json"
        with (
            mock.patch.object(formal, "read_labelled_source") as read,
            self.assertRaises(ValueError),
        ):
            self._run_with_seeds(output, (TEST[0], TEST[1] + 5))
        read.assert_not_called()
        self.assertFalse(output.exists())

    def test_a_changed_frozen_condition_stops(self):
        for changes in (
            {"feature_set": "riichi-wait-features-v1"},
            {"l2_grid": [{"l2": 1.0}]},
            {"a2_baseline": {**A2_BASELINE_SPEC, "probabilities": [0.0] * 34}},
            {"a2_baseline": {**A2_BASELINE_SPEC, "jeffreys": 1.0}},
        ):
            with self.subTest(changes=list(changes)):
                document = selection_document(**changes)
                self.selection.write_text(json.dumps(document), encoding="utf-8")
                self.selection_sha256 = sha(self.selection)
                self.assert_stops_before_labels()

    def test_a_malformed_revision_stops(self):
        self.assert_stops_before_labels(code_revision="abc")


def scored(seed, instance, candidate, reference, label=True):
    labels = (label,) + (False,) * 33
    row = V2Row(
        seed=seed,
        episode=(instance, 1),
        group="A1",
        subgroup=None,
        table=(),
        labels=labels,
    )
    return formal.ScoredRow(row, (candidate,) * 34, (reference,) * 34)


class MetricTest(unittest.TestCase):
    def test_log_loss_is_tile_then_row_then_episode_macro(self):
        rows = [
            scored(1, 0, 0.5, 0.5),
            scored(1, 0, 0.5, 0.5, label=False),
            scored(2, 0, 0.5, 0.5),
        ]
        first = (log(2) * 34) / 34
        result = formal.evaluate(rows, "candidate")
        self.assertAlmostEqual(result["log_loss"], first)
        self.assertEqual(result["riichi_episodes"], 2)
        self.assertEqual(result["per_game"]["1"]["episodes"], 1)

    def test_a_better_candidate_passes_and_a_worse_one_does_not(self):
        def rows(hit):
            # 正例の牌種（index 0）にhit、それ以外に1-hitを置く。比較対象は一様0.5
            candidate = (hit,) + (1.0 - hit,) * 33
            return [
                replace(scored(seed, instance, 0.5, 0.5), candidate=candidate)
                for seed in range(60)
                for instance in range(2)
            ]

        self.assertEqual(formal.judge_group("A1", rows(0.9))["verdict"], "PASS")
        self.assertEqual(
            formal.judge_group("A1", rows(0.1))["verdict"], "NOT-ESTABLISHED"
        )

    def test_an_interval_straddling_zero_is_not_established(self):
        # 44半荘はv2が良く、16半荘は悪い: 点推定は0付近で、区間は0をまたぐ
        rows = [
            replace(
                scored(seed, instance, 0.5, 0.5),
                candidate=((hit,) + (1.0 - hit,) * 33),
            )
            for seed in range(60)
            for hit in [0.9 if seed < 44 else 0.1]
            for instance in range(2)
        ]
        judged = formal.judge_group("A1", rows)
        interval = judged["delta"]["log_loss"]
        self.assertLess(interval["low_2.5"], 0.0)
        self.assertGreater(interval["high_97.5"], 0.0)
        self.assertEqual(judged["verdict"], "NOT-ESTABLISHED")

    def test_each_hold_threshold_alone_excludes(self):
        rows = [scored(seed, 0, 0.5, 0.5) for seed in range(60)]
        for hold in ((61, 1), (1, 61)):
            with (
                self.subTest(hold=hold),
                mock.patch.object(formal, "HOLD_MIN_HANCHAN", hold[0]),
                mock.patch.object(formal, "HOLD_MIN_EPISODES", hold[1]),
            ):
                self.assertEqual(formal.judge_group("A1", rows)["verdict"], "EXCLUDED")
        with (
            mock.patch.object(formal, "HOLD_MIN_HANCHAN", 60),
            mock.patch.object(formal, "HOLD_MIN_EPISODES", 60),
        ):
            self.assertNotEqual(formal.judge_group("A1", rows)["verdict"], "EXCLUDED")

    def test_the_reliability_table_gives_each_episode_equal_weight(self):
        # エピソード1は1行（全牌0.003）、エピソード2は3行（全牌0.4）
        rows = [scored(1, 0, 0.003, 0.5)] + [scored(2, 0, 0.4, 0.5)] * 3
        table = formal.evaluate(rows, "candidate")["reliability"]
        by_range = {(b["low"], b["high"]): b for b in table}
        low, middle = by_range[(0.0, 0.005)], by_range[(0.3, 0.5)]
        self.assertAlmostEqual(low["weight"], 34.0)
        self.assertAlmostEqual(middle["weight"], 34.0)
        self.assertAlmostEqual(middle["mean_probability"], 0.4)
        self.assertAlmostEqual(middle["positive_rate"], 1 / 34)
        self.assertEqual(by_range[(0.1, 0.2)], {"low": 0.1, "high": 0.2, "weight": 0.0})

    def test_probabilities_outside_the_clip_range_fail_closed(self):
        with self.assertRaises(RiichiWaitV2Error):
            formal.evaluate([scored(1, 0, 1.0, 0.5)], "candidate")


if __name__ == "__main__":
    unittest.main()
