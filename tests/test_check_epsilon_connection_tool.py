"""Epsilonの接続確認tool（`tools/check_epsilon_connection.py`）のtest。

Epsilonは使わない。同じフレームで話す偽のエンジンを子プロセスで動かす。
"""

import contextlib
import gzip
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from lisjong.policy_contract.seat import Seat
from lisjong.records.mjai_events import project_visible_event
from lisjong.records.mjai_tiles import tile_from_mjai
from lisjong.records.player_safe import PlayerSafeRoundState

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
_PATH = _TOOLS / "check_epsilon_connection.py"
_SPEC = importlib.util.spec_from_file_location("check_epsilon_connection", _PATH)
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)

# 合成の対局をそのまま返す偽のエンジン。引数は、toolの場所と動作の種類。
_FAKE_ENGINE = '''
import gzip, importlib.util, json, struct, sys

spec = importlib.util.spec_from_file_location("tool", sys.argv[1])
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
mode = sys.argv[2]
ids = {token: number for number, token in enumerate(tool.ACTION_TOKENS)}
games = tool.load_games(tool.DATA)
source, sink = sys.stdin.buffer, sys.stdout.buffer


def send(header, body=b""):
    data = json.dumps(header).encode()
    sink.write(struct.pack(">I", len(data)) + data + struct.pack(">I", len(body)))
    sink.write(body)
    sink.flush()


def block():
    size = source.read(4)
    if not size:
        sys.exit(0)
    return source.read(struct.unpack(">I", size)[0])


def document(game):
    """判断を、次のイベントの直前に置く。"""
    waiting = {}
    for index, moves, seat, legal, chosen in game["decisions"]:
        rows = [[ids[item], 0.25 * n] for n, item in enumerate(legal)]
        if mode == "different" and "pass" in legal:
            rows = [row for row in rows if row[0] != ids["pass"]]
        picked = [n for n, row in enumerate(rows) if row[0] == ids[chosen]] or [0]
        step = {"seat": seat, "candidates": rows, "chosen": picked[0]}
        waiting.setdefault((index, moves), []).append(step)
    rounds, places, position = [], {}, 0
    for line in game["record"]:
        kind = line["type"]
        if kind in ("start_game", "end_game"):
            continue
        if kind == "start_kyoku":
            rounds.append({"firstEvent": position, "steps": []})
            moves = 0
        steps = rounds[-1]["steps"]
        if kind in ("reach", "hora", "ryukyoku", *tool.MOVES):
            for step in waiting.pop((len(rounds) - 1, moves), []):
                steps.append(step)
                places[len(rounds) - 1, position, step["seat"]] = step
        steps.append({"event": kind})
        position += 1
        moves += kind in tool.MOVES
    assert not waiting, waiting
    return {"rounds": rounds, "temperature": 0.1}, places


if mode == "failed":
    send({"event": "failed", "error": {"code": "data_locked", "message": "x"}})
    sys.exit(1)
send({"event": "ready"})
results = {}
while True:
    header, body = json.loads(block()), block()
    command, request = header["command"], header["request"]
    answer, content = {"id": header["id"], "ok": True}, b""
    if command == "models":
        common = {"seats": 4, "available": True, "revision": "v4.0"}
        answer["response"] = {"models": [
            common | {"modelId": "attack", "version": "v4.0 Attack"},
            common | {"modelId": "x-balance", "version": "v4.0 Balance"},
            common | {"modelId": "old", "version": "prism-v2b v760"},
            common | {"modelId": "three", "version": "v4.0 3P", "seats": 3},
        ]}
    elif command == "importBytes":
        number = [tool.record_bytes(game) for game in games].index(body)
        if mode == "refuse" and number == 1:
            error = {"code": "invalid_record", "message": "no"}
            answer = {"id": header["id"], "ok": False, "error": error}
        else:
            answer["response"] = {"recordId": str(number)}
    elif command == "startAnalysis":
        results[request["recordId"]] = document(games[int(request["recordId"])])
        answer["response"] = {"jobId": request["recordId"], "status": "queued"}
    elif command == "job":
        job = request["jobId"]
        answer["response"] = {"jobId": job, "status": "completed", "resultId": job}
    elif command == "result":
        content = gzip.compress(json.dumps(results[request["resultId"]][0]).encode())
    elif command == "scenario":
        place = request["round"], request["eventIndex"], request["seat"]
        found = results[request["resultId"]][1][place]
        answer["response"] = {"candidates": found["candidates"]}
    send(answer, content)
'''


class RecordTest(unittest.TestCase):
    """同梱した合成の対局が、`lisjong`の牌譜の復元とも合うこと。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.games = tool.load_games(tool.DATA)

    def test_discards_match_the_restored_hand(self) -> None:
        checked = 0
        for game in self.games:
            expected = {
                (index, moves, seat): legal
                for index, moves, seat, legal, _ in game["decisions"]
            }
            index, moves = -1, 0
            states: dict[Seat, PlayerSafeRoundState] = {}
            accepted: set[int] = set()
            for event in game["record"]:
                kind = event["type"]
                if kind in ("start_game", "end_game"):
                    continue
                if kind == "start_kyoku":
                    index, moves = index + 1, 0
                    accepted = set()
                    states = {seat: PlayerSafeRoundState(seat) for seat in Seat}
                for seat, state in states.items():
                    state.apply(project_visible_event(event, seat))
                moves += kind in tool.MOVES
                if kind == "reach_accepted":
                    accepted.add(event["actor"])
                if kind != "tsumo" or event["actor"] in accepted:
                    continue
                actor = event["actor"]
                legal = expected[index, moves, actor]
                discards = {
                    tile_from_mjai(item.removesuffix("*"))
                    for item in legal
                    if item[0] in "123456789ESWNPFC"
                }
                hand = states[tuple(Seat)[actor]].own_concealed_tiles
                self.assertEqual(discards, set(hand))
                checked += 1
        self.assertGreater(checked, 1000)

    def test_scores_connect_across_rounds(self) -> None:
        for game in self.games:
            scores, deposits = [25_000] * 4, 0
            for event in game["record"]:
                match event["type"]:
                    case "start_kyoku":
                        self.assertEqual(event["scores"], scores)
                        self.assertEqual(event["kyotaku"], deposits)
                        self.assertEqual(sum(scores) + 1000 * deposits, 100_000)
                    case "reach_accepted":
                        scores[event["actor"]] -= 1000
                        deposits += 1
                    case "hora" | "ryukyoku" as kind:
                        scores = [
                            a + b for a, b in zip(scores, event["deltas"], strict=True)
                        ]
                        deposits = 0 if kind == "hora" else deposits
                    case "end_game":
                        scores[scores.index(max(scores))] += 1000 * deposits
                        self.assertEqual(event["scores"], scores)

    def test_rare_situations_are_included(self) -> None:
        kinds = Counter(
            event.get("reason", event["type"])
            for game in self.games
            for event in game["record"]
        )
        legal = {
            item.split("-")[0]
            for game in self.games
            for row in game["decisions"]
            for item in row[3]
        }
        for kind in ("ankan", "kakan", "daiminkan", "kyushukyuhai", "sukaikan"):
            self.assertGreater(kinds[kind], 0, kind)
        self.assertLessEqual({"riichi", "tsumo", "ron", "kyushu", "ankan"}, legal)
        known = set(tool.ACTION_TOKENS)
        for game in self.games:
            for row in game["decisions"]:
                self.assertLessEqual(set(row[3]), known)
                self.assertIn(row[4], row[3])


class ActionTokenTest(unittest.TestCase):
    def test_numbers_follow_the_published_sections(self) -> None:
        self.assertEqual(len(tool.ACTION_TOKENS), 372)
        # 同じ牌を出すチーは、鳴いた牌が違っても同じ表記になる。ほかは1つずつ違う。
        repeated = {
            name for name, count in Counter(tool.ACTION_TOKENS).items() if count > 1
        }
        self.assertEqual({name.split("-")[0] for name in repeated}, {"chi"})
        for number, expected in {
            33: "C",
            34: "1m*",
            68: "5mr",
            73: "5sr*",
            74: "chi-2m-3m",
            137: "chi-4m-5mr",
            155: "pon-1m-1m",
            191: "pon-5s-5sr",
            192: "daiminkan-1m",
            226: "ankan-1m",
            260: "kakan-1m",
            294: "riichi-1m",
            367: "riichi-5sr*",
            368: "tsumo",
            369: "ron",
            370: "pass",
            371: "kyushu",
        }.items():
            self.assertEqual(tool.action_token(number), expected)
        self.assertEqual(tool.action_token(372), "unknown-372")


class ConnectionTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.engine = self.folder / "app" / "resources" / "engine"
        for name, content in {
            "lib/epsilon-reviewer.jar": b"jar",
            "models/0/policy.json": b"{}",
            "models/0/m0/weights.bin": b"weights",
        }.items():
            path = self.engine / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        digest = tool._model_digest(self.engine / "models" / "0")
        model = {"modelId": "m", "revision": "v4.0", "checkpoint": "0"}
        (self.engine / "models" / "models.json").write_text(
            json.dumps({"models": [model | {"sha256": digest}]}), encoding="utf-8"
        )
        self.fake = self.folder / "fake_engine.py"
        self.fake.write_text(_FAKE_ENGINE, encoding="utf-8")

    def run_fake(self, mode: str) -> dict:
        command = [sys.executable, str(self.fake), str(_PATH), mode]
        with contextlib.redirect_stdout(io.StringIO()):
            return tool.run(self.engine, command, singles=5)

    def test_matching_engine_passes(self) -> None:
        result = self.run_fake("ok")
        self.assertEqual(set(result["verdict"].values()), {True})
        self.assertEqual(
            [model["modelId"] for model in result["models"]], ["x-balance", "attack"]
        )
        first, second = result["models"]
        self.assertEqual(first["counts"], {"compared": 1918})
        self.assertEqual(len(second["games"]), 1)
        self.assertEqual(first["single"]["count"], 5)
        self.assertEqual(first["single"]["different_values"], 0)
        self.assertEqual(result["engine"]["models"][0]["files"], "match")
        text = tool.describe(result)
        self.assertNotIn(str(self.folder), text)
        self.assertNotIn("NG", text)
        json.dumps(result)

    def test_different_legal_actions_are_reported(self) -> None:
        result = self.run_fake("different")
        self.assertFalse(result["verdict"]["合法手が全て一致した"])
        report = result["models"][0]
        self.assertGreater(report["counts"]["legal_mismatch"], 0)
        example = report["examples"][0]
        self.assertEqual(example["only_lisjong"], ["pass"])
        self.assertEqual(example["only_epsilon"], [])
        self.assertIn("NG: 合法手が全て一致した", tool.describe(result))

    def test_refused_record_does_not_stop_the_others(self) -> None:
        result = self.run_fake("refuse")
        self.assertFalse(result["verdict"]["合成の対局を全て受け付けた"])
        games = result["models"][0]["games"]
        self.assertEqual(["refused" in game for game in games], [False, True, False])
        self.assertIn("invalid_record: no", tool.describe(result))

    def test_startup_failure_stops(self) -> None:
        with self.assertRaisesRegex(tool.EngineRefused, "data_locked"):
            self.run_fake("failed")

    def test_engine_is_found_from_the_app_folder(self) -> None:
        for given in (
            self.folder / "app",
            self.folder / "app" / "Epsilon AI Reviewer.exe",
            self.engine,
        ):
            self.assertEqual(tool.find_engine(given), self.engine.resolve())
        with self.assertRaises(tool.CheckError):
            tool.find_engine(self.fake)

    def test_environment_does_not_touch_the_app_data(self) -> None:
        environment = tool.launch_environment(self.engine, self.folder / "work")
        for name in (
            "EPSILON_REVIEWER_DATA",
            "EPSILON_REVIEWER_LOGS",
            "DJL_CACHE_DIR",
            "ENGINE_CACHE_DIR",
        ):
            self.assertTrue(environment[name].startswith(str(self.folder / "work")))
        self.assertEqual(environment["DJL_OFFLINE"], "true")


class CompareTest(unittest.TestCase):
    EXPECTED = [[0, 1, 0, ["1m", "2m"], "1m"], [0, 2, 1, ["pass", "ron"], "ron"]]

    def decision(self, key, candidates, chosen=0) -> dict:
        return {"key": key, "event": 1, "candidates": candidates, "chosen": chosen}

    def test_each_difference_is_counted(self) -> None:
        counts, problems = tool.compare(
            self.EXPECTED,
            [
                self.decision((0, 1, 0), [[1, 0.0], [0, None]]),
                self.decision((0, 3, 2), [[0, 0.0]]),
            ],
        )
        self.assertEqual(
            counts,
            {
                "compared": 1,
                "chosen_mismatch": 1,
                "bad_value": 1,
                "extra": 1,
                "missing": 1,
            },
        )
        self.assertEqual(len(problems), 4)

    def test_unknown_choice_is_not_compared(self) -> None:
        counts, _ = tool.compare(
            self.EXPECTED[:1], [self.decision((0, 1, 0), [[0, 0.0], [1, 0.1]], None)]
        )
        self.assertEqual(counts, {"compared": 1})

    def test_data_format_is_checked(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json.gz"
            with self.assertRaises(tool.CheckError):
                tool.load_games(path)
            path.write_bytes(gzip.compress(b'{"format":"other"}'))
            with self.assertRaises(tool.CheckError):
                tool.load_games(path)


if __name__ == "__main__":
    unittest.main()
