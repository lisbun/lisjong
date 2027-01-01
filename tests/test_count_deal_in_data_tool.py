"""層別の件数を数えるtool（`tools/count_deal_in_data.py`）のtest。手作りの牌譜だけを使う。"""

import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from record_fixtures import dahai, pon, reach, reach_accepted, start_kyoku, tsumo

_PATH = Path(__file__).resolve().parents[1] / "tools" / "count_deal_in_data.py"
_SPEC = importlib.util.spec_from_file_location("count_deal_in_data", _PATH)
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)

# 席1は2s・5s待ちの平和。
HANDS = [
    "1p 1p 2p 4p 6p 7m 9m 1s 5s E S W N".split(),
    "1m 2m 3m 4m 5m 6m 7p 8p 9p 3s 4s 9s 9s".split(),
    "1m 4m 8m 8m 3p 5p 8p 7s 8s E E F C".split(),
    "2m 5m 9m 2p 6p 9p 1s 6s S W N P F".split(),
]


def turn(actor: int, pai: str) -> list[dict]:
    return [tsumo(actor, pai), dahai(actor, pai, tsumogiri=True)]


RIICHI_GAME = [
    start_kyoku(hands=HANDS),
    *turn(0, "W"),
    tsumo(1, "C"),
    reach(1),
    dahai(1, "C", tsumogiri=True),
    reach_accepted(1),
    *turn(2, "W"),
    *turn(3, "N"),
    *turn(0, "N"),
]
OPEN_GAME = [
    start_kyoku(hands=HANDS),
    *turn(0, "E"),
    pon(2, 0, "E", ["E", "E"]),
    dahai(2, "C"),
    *turn(3, "N"),
]


class CountTests(unittest.TestCase):
    def run_tool(self, games: dict[str, bytes]) -> tuple[dict, str]:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for game, data in games.items():
                (folder / f"{game}.jsonl.gz").write_bytes(data)
            results = [tool.count_file(path) for path in sorted(folder.iterdir())]
        summary = tool.summarize(results)
        return summary, json.dumps(summary)

    @staticmethod
    def encode(events: list[dict]) -> bytes:
        return gzip.compress("\n".join(map(json.dumps, events)).encode())

    def test_every_discard_counts_each_opponent_once(self) -> None:
        summary, _ = self.run_tool(
            {"a": self.encode(RIICHI_GAME), "b": self.encode(OPEN_GAME)}
        )
        self.assertEqual((summary["games"], summary["discards"]), (2, 8))
        groups = summary["layers"] | summary["opening_unchanged"]
        totals = [v["decisions"] for k, v in groups.items() if k.endswith("/all")]
        self.assertEqual(sum(totals), 8 * 3)

    def test_riichi_layer_counts_waits_rounds_and_hand_tiles(self) -> None:
        summary, _ = self.run_tool({"a": self.encode(RIICHI_GAME)})
        riichi = summary["layers"]["riichi/all"]
        # 立直後の3打牌。2s・5sの2牌種で待ち、5sは席0の手にだけある。
        self.assertEqual(riichi["decisions"], 3)
        self.assertEqual(riichi["tenpai"], 3)
        self.assertEqual(riichi["tenpai_rounds"], 1)
        self.assertEqual(riichi["can_ron_games"], 1)
        self.assertEqual(riichi["ron_tile_types"], 6)
        self.assertEqual(riichi["ron_tile_types_in_hand"], 1)
        self.assertEqual(riichi["shape_sequence_low"], 3)
        self.assertEqual(riichi["shape_sequence_high"], 3)

    def test_open_hand_is_its_own_layer(self) -> None:
        summary, _ = self.run_tool({"a": self.encode(OPEN_GAME)})
        self.assertEqual(summary["layers"]["open1/01-06"]["decisions"], 1)

    def test_excluded_opening_hands_keep_their_real_tenpai_counts(self) -> None:
        events = [start_kyoku(hands=HANDS), *turn(0, "W"), *turn(1, "C"), *turn(2, "W")]
        summary, _ = self.run_tool({"a": self.encode(events)})
        opening = summary["opening_unchanged"]
        self.assertEqual(summary["layers"], {})
        # 席1の配牌は聴牌。まだ打牌していない時と、1回ツモ切りした後に分かれる。
        self.assertEqual(opening["opening_unchanged/00"]["tenpai"], 1)
        self.assertEqual(opening["opening_unchanged/01"]["tenpai"], 1)
        self.assertEqual(opening["opening_unchanged/all"]["ron_tile_types"], 4)

    def test_broken_games_are_dropped_whole_and_reported(self) -> None:
        broken = [*RIICHI_GAME, dahai(1, "5z")]
        summary, text = self.run_tool(
            {
                "secret-game-id": self.encode(broken),
                "truncated": self.encode(RIICHI_GAME)[:40],
                "not-gzip": b"{}",
            }
        )
        self.assertEqual((summary["games"], summary["discards"]), (0, 0))
        self.assertEqual(summary["layers"], {})
        self.assertEqual(sum(summary["failed_games"].values()), 3)
        self.assertNotIn("secret-game-id", text)

    def test_existing_output_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "a.jsonl.gz").write_bytes(self.encode(OPEN_GAME))
            output = folder / "counts.json"
            output.write_text("kept")
            with self.assertRaises(SystemExit):
                tool.main([name, "--output", str(output)])
            self.assertEqual(output.read_text(), "kept")


if __name__ == "__main__":
    unittest.main()
