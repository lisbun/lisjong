"""Miaiの危険度と放銃率を比べるtool（`tools/miai_deal_in_blend.py`）のtest。

Miaiと牌譜は使わない。Miaiの答えは、形だけ同じ合成の値で代える。
"""

import array
import contextlib
import hashlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from record_fixtures import dahai, pon, reach, reach_accepted, start_kyoku, tsumo

from lisjong.deal_in.estimate import BAND_COUNT, band_lower_bounds
from lisjong.deal_in.provision import ADOPTED_MODEL
from lisjong.deal_in.rules import DealInPrediction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import miai_deal_in_blend as tool

HAS_TORCH = importlib.util.find_spec("torch") is not None
WIDTH = len(tool.COLUMNS)


def turn(actor: int, pai: str) -> list[dict]:
    return [tsumo(actor, pai), dahai(actor, pai, tsumogiri=True)]


def sample_events() -> list[dict]:
    """席1が立直し、席0が赤5mを切って放銃する1局。"""
    hands = [
        "5m 5mr 2p 3p 9p 1s 2s 7s E S W N 8m".split(),
        "1m 2m 3m 4m 6m 7p 8p 9p 3s 4s 5s 9s 9s".split(),
        "P P 2m 3m 3p 4p 5p 6s 7s 8s 1p C F".split(),
        "1m 4m 7m 2p 5p 8p 3s 6s 9s E S N F".split(),
    ]
    return [
        start_kyoku(hands=hands),
        *turn(0, "P"),
        pon(2, 0, "P", ["P", "P"]),
        dahai(2, "C"),
        *turn(3, "W"),
        tsumo(0, "1p"),
        dahai(0, "N"),
        tsumo(1, "E"),
        reach(1),
        dahai(1, "E", tsumogiri=True),
        reach_accepted(1),
        tsumo(2, "1p"),
        dahai(2, "F"),
        tsumo(3, "4p"),
        dahai(3, "4m"),
        tsumo(0, "W"),
        dahai(0, "5mr"),
        {
            "type": "hora",
            "actor": 1,
            "target": 0,
            "deltas": [-8000, 9000, 0, 0],
            "ura_markers": ["1p"],
        },
        {"type": "end_kyoku"},
    ]


def answer(chosen: str = "N") -> dict:
    """37行×3席の危険度。行と席ごとに違う値なので、取り違えれば分かる。"""
    probs = []
    for row in range(37):
        for opponent in range(3):
            rate = (row * 3 + opponent + 1) / 1000
            probs += [1 - rate, rate, 0, 0, 0, 0, 0]
    options = [
        ({"type": "dahai", "actor": 0, "pai": chosen, "tsumogiri": False}, 0.6),
        ({"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": False}, 0.1),
        ({"type": "dahai", "actor": 0, "pai": "5mr", "tsumogiri": False}, 0.3),
    ]
    return {
        "tile_danger": {
            "physical_tiles": 37,
            "opponents": 3,
            "classes": 7,
            "probs": probs,
        },
        "top_k": [{"mjai": action, "prob": prob} for action, prob in options],
    }


def fake_model():
    """どの牌も同じ放銃率を返す、採用したモデルの代わり。"""

    def predict(policy_input, opponent, activity):
        dealer = opponent == policy_input.round.dealer_seat
        return DealInPrediction(
            model_identity=ADOPTED_MODEL,
            tenpai=0.5,
            shapes=((0.5, 0.1, 0.1, 0.1, 0.1, 0.1),) * 34,
            bands=(((1.0,) + (0.0,) * (BAND_COUNT - 1),) * 5,) * 37,
            band_mean_points=tuple(map(float, band_lower_bounds(dealer))),
        )

    return SimpleNamespace(identity=ADOPTED_MODEL, predict=predict)


def built_rows(events: list[dict]) -> tuple[list[dict], dict]:
    own = [i for i, e in enumerate(events) if e["type"] == "tsumo" and e["actor"] == 0]
    answers = {i: tool.used_values(answer()) for i in own}
    data, counts = tool.game_rows(events, 0, fake_model(), answers)
    values = array.array("f", data)
    rows = [
        dict(zip(tool.COLUMNS, values[i : i + WIDTH], strict=True))
        for i in range(0, len(values), WIDTH)
    ]
    return rows, counts


class VisibleTests(unittest.TestCase):
    def test_hidden_information_never_reaches_miai(self) -> None:
        events = sample_events()
        changed = json.loads(json.dumps(events))
        changed[0]["tehais"][1:] = [["1z"] * 13] * 3
        for event in changed:
            if event["type"] == "tsumo" and event["actor"] != 0:
                event["pai"] = "9m"
            event["names"] = ["someone"] * 4
            event["ura_markers"] = ["9s"]
        self.assertEqual(
            [tool.visible_to(e, 0) for e in events],
            [tool.visible_to(e, 0) for e in changed],
        )
        self.assertEqual(
            tool.visible_to({"type": "start_game", "names": ["secret"] * 4}, 2),
            {"type": "start_game", "id": 2, "names": ["A", "B", "C", "D"]},
        )

    def test_unknown_events_stop(self) -> None:
        with self.assertRaises(KeyError):
            tool.visible_to({"type": "new_kind"}, 0)


class RowTests(unittest.TestCase):
    def test_predictions_and_truth_are_joined_on_the_same_tile_and_seat(self) -> None:
        rows, counts = built_rows(sample_events())
        self.assertEqual(counts["decisions"], 3)
        last = [r for r in rows if r["decision"] == 2]
        for row in last:
            # 5mは通常牌も切れるので、赤5の行ではなく通常の5の行を使う。
            expected = (row["tile"] * 3 + row["opponent"] + 1) / 1000
            self.assertAlmostEqual(row["miai"], expected, places=6)
        riichi = {r["tile"]: r for r in last if r["opponent"] == 0}
        self.assertEqual(riichi[4]["cell"], tool.CELLS.index("riichi/01-06"))
        self.assertEqual(
            (riichi[4]["ron"], riichi[4]["thrown"], riichi[4]["ronned"]), (1, 1, 1)
        )
        self.assertEqual(sum(r["ronned"] for r in rows), 1)
        # 立直の宣言牌は現物。採点しない行として残る。
        self.assertEqual(riichi[27]["kind"], tool.CERTAIN_ZERO)
        self.assertEqual((riichi[27]["lisjong"], riichi[27]["ron"]), (0, 0))

    def test_policy_uses_the_best_discard_of_each_tile_type(self) -> None:
        policy, chosen = tool.discard_policy(answer())
        self.assertEqual(policy, {30: 0.6, 4: 0.3})
        self.assertEqual(chosen, 30)

    def test_red_five_alone_uses_the_red_row(self) -> None:
        events = sample_events()
        events[0]["tehais"][0][0] = "4m"
        rows, _ = built_rows(events)
        five = next(r for r in rows if r["tile"] == 4 and r["opponent"] == 1)
        self.assertAlmostEqual(five["miai"], (34 * 3 + 1 + 1) / 1000, places=6)

    def test_changed_danger_layout_stops(self) -> None:
        bad = answer()
        bad["tile_danger"]["opponents"] = 4
        with self.assertRaises(ValueError):
            tool.danger_table(bad)

    def test_every_actual_ron_on_the_discard_is_counted(self) -> None:
        hora = {"type": "hora", "target": 0}
        events = [dahai(0, "1m"), {**hora, "actor": 1}, {**hora, "actor": 2}]
        self.assertEqual(tool._rons_after(events, 0), {1, 2})
        self.assertEqual(tool._rons_after([dahai(0, "1m"), tsumo(1, "2m")], 0), set())


class StoredAnswerTests(unittest.TestCase):
    def test_miai_is_asked_once_and_other_logs_are_refused(self) -> None:
        events = sample_events()
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(tool, "ask_miai", return_value={9: answer()}) as ask,
        ):

            def stored(raw: bytes, seat: int = 0):
                root = Path(folder)
                return tool.stored_answers(root, root, "game", raw, seat, events)

            first = stored(b"log")
            self.assertEqual(stored(b"log"), first)
            self.assertEqual(ask.call_count, 1)
            danger, policy, chosen = first[9]
            self.assertEqual(danger, tool.danger_table(answer()))
            self.assertEqual((policy, chosen), tool.discard_policy(answer()))
            for raw, seat in ((b"other", 0), (b"log", 1)):
                with self.assertRaisesRegex(ValueError, "another log"):
                    stored(raw, seat)


class VerdictTests(unittest.TestCase):
    def result(self, difference, interval, actual=-0.01, ratio=1.0) -> str:
        def part(value, ends):
            return {"dama": {"blend_vs_miai": {"difference": value, "interval": ends}}}

        scored = {
            "ron": {
                "groups": part(difference, interval),
                "cells": {"dama/01-06": {"hits": 10.0, "ratio": ratio}},
            },
            "ronned": {"groups": part(actual, [-1, 1]), "cells": {}},
        }
        return tool.verdict(scored, "dama")

    def test_unclear_is_not_reported_as_no_effect(self) -> None:
        self.assertEqual(self.result(-0.02, [-0.03, -0.01]), "advance")
        self.assertEqual(self.result(-0.001, [-0.004, 0.002]), "no_effect")
        self.assertEqual(self.result(-0.01, [-0.03, 0.01]), "undecided")
        # 確かに良いが、意味のある差に届くか分からない。
        self.assertEqual(self.result(-0.004, [-0.007, -0.001]), "undecided")

    def test_guards_block_an_advance(self) -> None:
        self.assertEqual(self.result(-0.02, [-0.03, -0.01], actual=0.01), "undecided")
        self.assertEqual(self.result(-0.02, [-0.03, -0.01], ratio=1.2), "undecided")


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class BlendTests(unittest.TestCase):
    """真の対数オッズが2つの予測の平均になる合成データ。"""

    def write(self, root: Path, name: str, use: str, games: int, seed: int) -> Path:
        import torch

        rng = random.Random(seed)
        path = root / name
        path.mkdir()
        entries, parts = [], []
        for game in range(games):
            values = array.array("f")
            for n in range(150):
                a, b = rng.gauss(-2, 1), rng.gauss(-2, 1)
                ron = rng.random() < torch.tensor((a + b) / 2).sigmoid().item()
                cell = rng.choice((0, 4, 12))
                miai, own = torch.tensor([a, b]).sigmoid().tolist()
                thrown = n % 3 == 0
                row = (n, 0, cell, 3, tool.MAIN, miai, own, 5000, ron, thrown)
                values.extend((*row, ron and thrown, 0.1, 0))
            parts.append(values.tobytes())
            entries.append({"id": f"{name}-{game}", "bytes": len(parts[-1])})
        data = b"".join(parts)
        (path / "rows.f32").write_bytes(data)
        index = {
            "columns": list(tool.COLUMNS),
            "use": use,
            "rows_sha256": hashlib.sha256(data).hexdigest(),
            "miai": {"bot": "B"},
            "deal_in_model": ADOPTED_MODEL,
            "sources": {"lisjong": "1"},
            "collect_tool_sha256": "1",
            "games": entries,
        }
        (path / "index.json").write_text(json.dumps(index), encoding="utf-8")
        return path

    def run_tool(self, *arguments: object) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            tool.main([str(a) for a in arguments])

    def test_blend_is_fitted_frozen_and_judged_once(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fit = self.write(root, "fit", "FIT", 80, 1)
            judge = self.write(root, "judge", "JUDGE", 80, 2)
            freeze = root / "freeze.json"
            self.run_tool("fit", "--rows", fit, "--out", freeze)
            frozen = json.loads(freeze.read_text(encoding="utf-8"))
            for cell in (0, 4, 12):
                _, miai, own = frozen["coefficients"]["blend"][cell]
                self.assertAlmostEqual(miai, 0.5, delta=0.15)
                self.assertAlmostEqual(own, 0.5, delta=0.15)
            self.assertIsNone(frozen["coefficients"]["blend"][1])
            self.assertEqual(set(frozen["trial"]["verdict"].values()), {"advance"})
            digest = hashlib.sha256(freeze.read_bytes()).hexdigest()
            command = ("judge", "--freeze", freeze, "--freeze-sha256", digest)
            with self.assertRaises(SystemExit):
                self.run_tool(*command, "--rows", fit, "--out", root / "x.json")
            self.run_tool(*command, "--rows", judge, "--out", root / "result.json")
            result = json.loads((root / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(
                result["verdict"],
                {"riichi": "advance", "open": "advance", "dama": "advance"},
            )
            with self.assertRaises(FileExistsError):
                self.run_tool(*command, "--rows", judge, "--out", root / "again.json")

    def test_changed_rules_stop_the_judgement(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fit = self.write(root, "fit", "FIT", 6, 1)
            judge = self.write(root, "judge", "JUDGE", 6, 2)
            freeze = root / "freeze.json"
            self.run_tool("fit", "--rows", fit, "--out", freeze)
            index = json.loads((judge / "index.json").read_text(encoding="utf-8"))
            index["sources"] = {"lisjong": "2"}
            (judge / "index.json").write_text(json.dumps(index), encoding="utf-8")
            digest = hashlib.sha256(freeze.read_bytes()).hexdigest()
            with self.assertRaisesRegex(SystemExit, "sources differs"):
                self.run_tool(
                    *("judge", "--rows", judge, "--freeze", freeze),
                    *("--freeze-sha256", digest, "--out", root / "result.json"),
                )
            self.assertFalse(freeze.with_suffix(".judged").exists())

    def test_a_game_on_both_sides_stops(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = self.write(root, "same", "FIT", 6, 1)
            freeze = root / "freeze.json"
            self.run_tool("fit", "--rows", rows, "--out", freeze)
            index = json.loads((rows / "index.json").read_text(encoding="utf-8"))
            index["use"] = "JUDGE"
            (rows / "index.json").write_text(json.dumps(index), encoding="utf-8")
            digest = hashlib.sha256(freeze.read_bytes()).hexdigest()
            with self.assertRaisesRegex(SystemExit, "both sides"):
                self.run_tool(
                    *("judge", "--rows", rows, "--freeze", freeze),
                    *("--freeze-sha256", digest, "--out", root / "result.json"),
                )


class CollectTests(unittest.TestCase):
    def test_judge_days_must_be_fixed_first(self) -> None:
        options = SimpleNamespace(use="JUDGE")
        with mock.patch.dict(tool.DAYS, {"JUDGE": ()}):
            with self.assertRaisesRegex(SystemExit, "not fixed"):
                tool.collect(options)


if __name__ == "__main__":
    unittest.main()
