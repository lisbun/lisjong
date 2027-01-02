"""読みと正解を書き出すtool（`tools/export_deal_in_reads.py`）のtest。

牌譜も重みも使わない。モデルは、形だけ同じ合成の予測で代える。
"""

import gzip
import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from record_fixtures import dahai, pon, reach, reach_accepted, start_kyoku, tsumo

from lisjong.deal_in.estimate import BAND_COUNT, band_lower_bounds
from lisjong.deal_in.provision import ADOPTED_MODEL
from lisjong.deal_in.rules import DealInPrediction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import export_deal_in_reads as tool


def turn(actor: int, pai: str) -> list[dict]:
    return [tsumo(actor, pai), dahai(actor, pai, tsumogiri=True)]


def sample_events() -> list[dict]:
    """席2がポン、席1が立直し、席0が赤5mを切って放銃する1局。"""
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


def fake_model():
    """自分の手牌の枚数で値が変わる、採用したモデルの代わり。"""

    def predict(policy_input, opponent, activity):
        dealer = opponent == policy_input.round.dealer_seat
        return DealInPrediction(
            model_identity=ADOPTED_MODEL,
            tenpai=0.5,
            shapes=((0.5, 0.1, 0.1, 0.1, 0.1, 0.1),) * 34,
            bands=(((0.75, 0.25) + (0.0,) * (BAND_COUNT - 2),) * 5,) * 37,
            band_mean_points=tuple(map(float, band_lower_bounds(dealer))),
        )

    return SimpleNamespace(identity=ADOPTED_MODEL, predict=predict)


def parts_of(events: list[dict], count: int = 100):
    """打った順に並べた局面と件数。"""
    parts, counts = tool.game_parts(events, "game", count, fake_model())
    return sorted(parts, key=lambda part: len(part[0]["ev"])), counts


def last_of_seat_zero(parts):
    position, reads, answers = [p for p in parts if p[0]["me"] == 0][-1]
    return (
        position,
        {read["opp"]: read for read in reads},
        {answer["opp"]: answer for answer in answers},
    )


class PositionTests(unittest.TestCase):
    def test_a_position_ends_with_the_draw_or_call_of_the_seat(self) -> None:
        parts, counts = parts_of(sample_events())
        self.assertEqual([p[0]["me"] for p in parts], [0, 2, 3, 0, 2, 3, 0])
        for position, _, _ in parts:
            self.assertEqual(position["ev"][0]["type"], "start_kyoku")
            self.assertIn(position["ev"][-1]["type"], ("tsumo", "chi", "pon"))
            self.assertEqual(position["ev"][-1]["actor"], position["me"])
        self.assertEqual(counts["own_riichi_declared"], 1)

    def test_other_hands_draws_and_private_fields_are_hidden(self) -> None:
        for position, _, _ in parts_of(sample_events())[0]:
            me = position["me"]
            for seat, hand in enumerate(position["ev"][0]["tehais"]):
                self.assertEqual(set(hand) == {"?"}, seat != me)
                self.assertEqual(len(hand), 13)
            for event in position["ev"][1:]:
                if event["type"] == "tsumo":
                    self.assertEqual(event["pai"] == "?", event["actor"] != me)
            self.assertNotIn("ura", json.dumps(position))
            self.assertNotIn("deltas", json.dumps(position))

    def test_discards_after_the_own_riichi_are_left_out(self) -> None:
        events = sample_events()
        events[-3:-2] = [dahai(0, "W", tsumogiri=True), *turn(1, "S")]
        del events[-2:]
        parts, counts = parts_of(events)
        self.assertNotIn(1, [p[0]["me"] for p in parts])
        self.assertEqual(counts["own_riichi_accepted"], 1)

    def test_a_dora_opened_after_the_draw_is_left_out(self) -> None:
        events = sample_events()
        dora = {"type": "dora", "dora_marker": "9s"}
        at = len(events) - 3
        self.assertEqual(
            tool.seen_before(events[:at] + [dora] + events[at:], at + 1, 0),
            tool.seen_before(events, at, 0),
        )

    def test_unknown_records_stop(self) -> None:
        with self.assertRaises(KeyError):
            tool.visible_to({"type": "new_kind"}, 0)


class ReadTests(unittest.TestCase):
    def test_reads_follow_the_published_estimate(self) -> None:
        _, reads, _ = last_of_seat_zero(parts_of(sample_events())[0])
        riichi = reads[1]
        self.assertEqual(
            (riichi["status"], riichi["ready"], riichi["asleep"]),
            ("provided", 1.0, False),
        )
        self.assertEqual(riichi["model"], ADOPTED_MODEL)
        self.assertEqual(len(riichi["shape"]), 34)
        self.assertEqual((len(riichi["band"]), len(riichi["known"])), (37, 37))
        # 赤5は通常の5の直後。待ち形の合計と点数帯の合計は同じ。
        self.assertAlmostEqual(
            math.fsum(riichi["shape"][4]), math.fsum(riichi["band"][5]), places=5
        )
        # 立直の宣言牌Eと、その後に通ったFと4mは、確実な0。
        self.assertLessEqual({27, 32, 3}, set(riichi["zero"]))
        self.assertEqual(riichi["shape"][27], [0.0] * 5)

    def test_an_opponent_that_only_threw_its_draws_is_asleep(self) -> None:
        parts, counts = parts_of(sample_events())
        second = [p for p in parts if p[0]["me"] == 0][1]
        reads = {read["opp"]: read for read in second[1]}
        self.assertEqual((reads[3]["asleep"], reads[3]["ready"]), (True, 0.0))
        self.assertIsNone(reads[3]["model"])
        self.assertFalse(reads[2]["asleep"])
        self.assertGreater(counts["asleep"], 0)

    def test_cells_that_did_not_pass_have_no_values(self) -> None:
        with mock.patch(
            "lisjong.deal_in.provision.NOT_PROVIDED_CELLS",
            frozenset({("riichi", "01-06")}),
        ):
            _, reads, _ = last_of_seat_zero(parts_of(sample_events())[0])
        read = reads[1]
        self.assertEqual((read["status"], read["parts"]), ("not_provided", False))
        self.assertEqual((read["ready"], read["shape"], read["band"]), (None,) * 3)
        self.assertIn(27, read["zero"])

    def test_hidden_tiles_never_change_positions_or_reads(self) -> None:
        """席0から見えない手牌・ツモ・未来を変える。変わるのは正解だけ。"""
        changed = sample_events()
        hands = changed[0]["tehais"]
        # 席1の待ちが5mから3mに変わる。
        hands[1][hands[1].index("6m")], hands[2][hands[2].index("2m")] = "2m", "6m"
        hands[1][hands[1].index("3s")], hands[3][hands[3].index("6s")] = "6s", "3s"
        draw = next(e for e in changed if e["type"] == "tsumo" and e["actor"] == 2)
        draw["pai"] = "9m"
        changed[-2]["ura_markers"] = ["7z"]
        before = [p for p in parts_of(sample_events())[0] if p[0]["me"] == 0]
        after = [p for p in parts_of(changed)[0] if p[0]["me"] == 0]
        self.assertEqual([p[:2] for p in before], [p[:2] for p in after])
        self.assertEqual(before[-1][2][0]["ron"], [4])
        self.assertEqual(after[-1][2][0]["ron"], [2])


class AnswerTests(unittest.TestCase):
    def test_answers_are_joined_on_the_same_seat_and_tile(self) -> None:
        _, reads, answers = last_of_seat_zero(parts_of(sample_events())[0])
        # 席1は46mの嵌張で、5mだけを待つ。
        self.assertEqual(
            (answers[1]["ron"], answers[1]["shapes"], answers[1]["ready"]),
            ([4], [3], True),
        )
        self.assertEqual(answers[3]["ron"], [])
        for seat, answer in answers.items():
            self.assertEqual(answer["zero"], reads[seat]["zero"])
            self.assertFalse(set(answer["use"]) & set(answer["zero"]))
        self.assertIn(4, answers[1]["use"])

    def test_a_zero_that_can_be_ronned_stops(self) -> None:
        state = next(
            s
            for d in tool.recorded_discards(sample_events())
            for s in d.full_states
            if int(d.policy_input.self_seat) == 0
            and int(s.opponent) == 1
            and len(s.rivers[0]) == 2
        )
        with self.assertRaises(ValueError):
            tool.answer_of(state, {4}, [4])


class SelectionTests(unittest.TestCase):
    def test_the_choice_is_fixed_by_the_game_and_limited(self) -> None:
        first = tool.chosen_discards(sample_events(), "a", 3)[0]
        again = tool.chosen_discards(sample_events(), "a", 3)[0]
        other = tool.chosen_discards(sample_events(), "b", 3)[0]
        indexes = [[d.event_index for d in part] for part in (first, again, other)]
        self.assertEqual(indexes[0], indexes[1])
        self.assertNotEqual(indexes[0], indexes[2])
        self.assertEqual(len(indexes[0]), 3)

    def test_joined_gzip_members_read_as_one_file(self) -> None:
        data = tool._lines([{"a": 1}]) + tool._lines([{"a": 2}, {"a": 3}])
        rows = [json.loads(x) for x in gzip.decompress(data).decode().splitlines()]
        self.assertEqual(rows, [{"a": 1}, {"a": 2}, {"a": 3}])


if __name__ == "__main__":
    unittest.main()
