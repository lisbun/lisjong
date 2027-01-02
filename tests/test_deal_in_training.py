"""放銃率モデルの行・学習・採点・判定（lisbun/lisjong#421、実行票v3）。合成データだけを使う。"""

import gzip
import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest import mock

from record_fixtures import dahai, pon, reach, reach_accepted, start_kyoku, tsumo

from lisjong.candidate_boundary import FORBIDDEN_LISJONG_MODULES
from lisjong.deal_in.estimate import (
    DEAL_IN_TILES,
    CandidateKind,
    DealInCandidate,
    DealInStatus,
    band_lower_bounds,
)
from lisjong.deal_in.examples import (
    EXCLUDED,
    RON_ROW,
    ROW_COLUMNS,
    GameRows,
    decision_selected,
    game_rows,
    write_rows,
)
from lisjong.deal_in.features import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    TILE_CLASSES,
    TILE_TYPES,
    discardable_tiles,
)
from lisjong.deal_in.rules import estimate_opponent_deal_in, opening_hand_unchanged
from lisjong.deal_in.truth import deal_in_truth
from lisjong.records.discards import recorded_discards

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from lisjong.deal_in import calibration, network, scoring, training

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import deal_in_experiment as experiment
    import deal_in_rows as rows_tool


def hand(text: str) -> list[str]:
    return text.split()


def turn(actor: int, pai: str) -> list[dict]:
    return [tsumo(actor, pai), dahai(actor, pai, tsumogiri=True)]


def sample_events() -> list[dict]:
    """立直者・副露者・門前の相手を含み、赤5と通常5の待ちがある1局。"""
    hands = [
        hand("5m 5mr 2p 3p 9p 1s 2s 7s E S W N 8m"),
        hand("1m 2m 3m 4m 6m 7p 8p 9p 3s 4s 5s 9s 9s"),
        hand("P P 2m 3m 3p 4p 5p 6s 7s 8s 1p C F"),
        hand("1m 4m 7m 2p 5p 8p 3s 6s 9s E S N F"),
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
        *turn(0, "W"),
        *turn(1, "N"),
        *turn(2, "9m"),
        tsumo(3, "1p"),
        dahai(3, "1m"),
        tsumo(0, "8s"),
        dahai(0, "S"),
    ]


class RowTests(unittest.TestCase):
    def test_rows_match_the_truth(self) -> None:
        events = sample_events()
        built = game_rows(events, "game")
        rons = [
            RON_ROW.unpack_from(built.rons, i) for i in range(0, len(built.rons), 72)
        ]
        row = skipped = ron = 0
        shapes = set()
        for recorded in recorded_discards(events):
            for state, activity in zip(
                recorded.full_states, recorded.activities, strict=True
            ):
                if opening_hand_unchanged(
                    recorded.policy_input, state.opponent, activity
                ):
                    skipped += 1
                    continue
                truth = deal_in_truth(state)
                start = row * (len(built.rows) // built.row_count)
                data = built.rows[start : start + len(built.rows) // built.row_count]

                def part(name: str) -> bytes:
                    return data[slice(*ROW_COLUMNS[name])]

                self.assertEqual(part("tenpai")[0], truth.tenpai)
                for index, tile in enumerate(truth.rows):
                    position = TILE_TYPES.index(tile.tile.tile_type)
                    if tile.shape is None:
                        continue
                    self.assertEqual(part("label")[position], tile.shape)
                    values = rons[ron]
                    self.assertEqual(values[:3], (row, index, tile.shape))
                    self.assertAlmostEqual(
                        sum(values[10:]), float(tile.expected_points), places=2
                    )
                    shapes.add(tile.shape)
                    ron += 1
                playable = {
                    t.tile_type for t in discardable_tiles(recorded.policy_input)
                }
                for position, tile_type in enumerate(TILE_TYPES):
                    if part("discardable")[position]:
                        self.assertIn(tile_type, playable)
                        self.assertNotEqual(part("label")[position], EXCLUDED)
                row += 1
        self.assertEqual((row, skipped), (built.row_count, built.skipped_opening))
        self.assertEqual(ron, len(rons))
        self.assertGreater(len(shapes), 1)

    def test_tiles_without_any_possible_shape_are_excluded(self) -> None:
        """4枚とも判断者が持つ字牌は、国士無双のない副露者には当たらない。"""
        hands = sample_events()[0]["tehais"]
        hands[0] = hand("W W W W 5m 5mr 2p 3p 9p 1s 2s 7s 8m")
        events = [
            start_kyoku(hands=hands),
            *turn(0, "P"),
            pon(2, 0, "P", ["P", "P"]),
            dahai(2, "C"),
            tsumo(3, "4p"),
            dahai(3, "4m"),
            tsumo(0, "1p"),
            dahai(0, "W"),
        ]
        built = game_rows(events, "game")
        width = len(built.rows) // built.row_count
        west = 27 + 2
        found = {}
        for start in range(0, len(built.rows), width):
            data = built.rows[start : start + width]
            seat = data[ROW_COLUMNS["opponent"][0]]
            found[seat] = tuple(
                data[ROW_COLUMNS[name][0] + west]
                for name in ("label", "possible", "discardable")
            )
        # 副露者は除く。門前の相手には国士無双があり得るので、0と数えて残す。
        self.assertEqual(found[2], (EXCLUDED, 0, 0))
        self.assertEqual((found[3][0], found[3][2]), (0, 1))
        self.assertGreater(found[3][1], 0)

    def test_thinning_depends_only_on_identity(self) -> None:
        picked = [decision_selected("g", i, "s", 4) for i in range(4000)]
        self.assertEqual(
            picked, [decision_selected("g", i, "s", 4) for i in range(4000)]
        )
        self.assertAlmostEqual(sum(picked) / 4000, 0.25, delta=0.03)
        self.assertTrue(all(decision_selected("g", i, "s", 1) for i in range(10)))


def synthetic_game(seed: int, rows: int = 60) -> GameRows:
    """15区分をすべて含む乱数の行。own_handの1つ目の値が大きいほど当たりやすい。"""
    r = random.Random(seed)
    data, rons = bytearray(), bytearray()
    for row in range(rows):
        layer, band = row % 5, row // 5 % 3
        features = bytearray(r.randrange(4) for _ in range(FEATURE_COUNT))
        for name, value in (
            ("target_riichi", layer == 0),
            ("target_open_melds", layer % 4),
            ("turn", (3, 9, 15)[band]),
        ):
            features[FEATURE_NAMES.index(name)] = value
        tenpai = layer == 0 or r.random() < 0.2 + 0.2 * features[0]
        label = bytearray(34)
        for tile in range(34):
            if r.random() < 0.1:
                label[tile] = EXCLUDED
            elif tenpai and r.random() < 0.15:
                label[tile] = r.randrange(1, 6)
        discardable = bytes(x != EXCLUDED and r.random() < 0.5 for x in label)
        discardable37 = bytes(
            discardable[TILE_TYPES.index(tile.tile_type)] for tile in DEAL_IN_TILES
        )
        for index, tile in enumerate(DEAL_IN_TILES):
            shape = label[TILE_TYPES.index(tile.tile_type)]
            if 1 <= shape <= 5:
                chosen = r.randrange(7)
                points = band_lower_bounds(False)[chosen]
                bands = [float(i == chosen) for i in range(7)]
                rons += RON_ROW.pack(
                    row, index, shape, *bands, *(points * b for b in bands)
                )
        data += features
        data += bytes((row % 8, 1, layer, band, 0, tenpai))
        data += label + bytes([31]) * 34 + discardable
        data += bytes(r.randrange(len(TILE_CLASSES)) for _ in range(34))
        data += discardable37
    return GameRows(bytes(data), bytes(rons), rows, 0)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TorchTestCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        torch.manual_seed(1)
        # 小さな計算では、スレッドに分けると10倍ほど遅くなる。
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        patch = mock.patch.object(experiment, "THREADS", 1)
        patch.start()
        self.addCleanup(patch.stop)

    def rows(self, games: int = 6, name: str = "rows", first: int = 0):
        path = self.folder / name
        write_rows(
            path,
            ((f"g{i}", synthetic_game(i)) for i in range(first, first + games)),
            {},
        )
        return training.load_rows(path)


class RowFileTests(TorchTestCase):
    def test_prefix_and_rons_keep_their_rows(self) -> None:
        rows = self.rows()
        part = rows.first_games(2)
        self.assertEqual((len(rows), len(part), part.game_count), (360, 120, 2))
        index = torch.tensor([3, 70, 119])
        position, rons = part.rons_of(index)
        expected = [
            (place, *rows.ron_values[i].tolist())
            for place, row in enumerate(index.tolist())
            for i in range(len(rows.ron_row))
            if rows.ron_row[i] == row
        ]
        self.assertEqual(
            [(p, *v) for p, v in zip(position.tolist(), rons.tolist(), strict=True)],
            expected,
        )

    def test_changed_files_are_rejected(self) -> None:
        self.rows()
        path = self.folder / "rows" / "rons.bin"
        data = bytearray(path.read_bytes())
        data[20] ^= 1
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            training.load_rows(self.folder / "rows")


class NetworkTests(TorchTestCase):
    MEANS = tuple(
        tuple(float(low + 10) for low in band_lower_bounds(dealer))
        for dealer in (False, True)
    )

    def test_inference_never_loads_truth(self) -> None:
        code = (
            "import sys, lisjong.deal_in.network\n"
            f"forbidden = {FORBIDDEN_LISJONG_MODULES!r}\n"
            "loaded = [name for name in sys.modules "
            "if any(name == f or name.startswith(f + '.') for f in forbidden)]\n"
            "assert not loaded, loaded\n"
        )
        subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True)

    def test_batch_scores_equal_the_public_output(self) -> None:
        """採点で使う確率・点数帯・期待失点が、規則を通した出力と一致する。"""
        events = sample_events()
        path = self.folder / "real"
        write_rows(path, [("game", game_rows(events, "game"))], {})
        rows = training.load_rows(path)
        net = network.DealInNetwork((16,))
        net.calibrated = True
        for values in (
            net.tenpai_calibration,
            net.shape_calibration,
            net.band_calibration,
        ):
            values += torch.rand_like(values) - 0.5
        model = network.save_model(self.folder / "model", net, self.MEANS)
        batch = rows.rows[:]
        self.assertTrue(
            torch.equal(
                network.feature_cells(training.column(batch, "features")),
                training.column(batch, "layer").long() * 3
                + training.column(batch, "turn_band"),
            )
        )
        with torch.no_grad():
            deal_in = scoring.network_deal_in(model.network, batch)
        table = scoring.RateTable.from_rows(rows)
        edges = [[] for _ in scoring.CELLS]
        stats = scoring.statistics(
            model.network, model.band_means, table, edges, rows
        ).sum((0, 1))
        bands = [0.0] * 7
        error = 0.0
        row = compared = 0
        for recorded in recorded_discards(events):
            for state, activity in zip(
                recorded.full_states, recorded.activities, strict=True
            ):
                public, opponent = recorded.policy_input, state.opponent
                if opening_hand_unchanged(public, opponent, activity):
                    continue
                result = estimate_opponent_deal_in(
                    public,
                    opponent,
                    activity,
                    [DealInCandidate(CandidateKind.DISCARD, t) for t in DEAL_IN_TILES],
                    model.predict(public, opponent, activity),
                    decision_id="d",
                )
                truth = deal_in_truth(state)
                playable = discardable_tiles(public)
                for index, candidate in enumerate(result.candidates):
                    if candidate.status is not DealInStatus.PROVIDED:
                        continue
                    tile = candidate.candidate.tile
                    certain = candidate.zero_reason is not None
                    used = tile in playable and not certain
                    self.assertEqual(
                        bool(training.column(batch, "discardable37")[row, index]), used
                    )
                    if certain:
                        continue
                    value = candidate.probabilities
                    position = TILE_TYPES.index(tile.tile_type)
                    self.assertAlmostEqual(
                        float(deal_in[row, position]), value.deal_in, places=6
                    )
                    compared += 1
                    if used:
                        bands = [a + b for a, b in zip(bands, value.bands, strict=True)]
                        actual = float(truth.rows[index].expected_points or 0)
                        error += (value.expected_points - actual) ** 2
                row += 1
        self.assertGreater(compared, 200)
        for got, want in zip(
            stats[scoring.STATISTICS["band_predicted"]].tolist(), bands, strict=True
        ):
            self.assertAlmostEqual(got, want, places=4)
        got = float(stats[scoring.STATISTICS["points_error"]])
        self.assertAlmostEqual(got / error, 1.0, places=5)

    def test_saved_model_is_identical_and_strict(self) -> None:
        net = network.DealInNetwork((8, 4))
        path = self.folder / "model"
        saved = network.save_model(path, net, self.MEANS)
        loaded = network.load_model(path)
        self.assertEqual(saved.identity, loaded.identity)
        for a, b in zip(net.parameters(), loaded.network.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaises(FileExistsError):
            network.save_model(path, net, self.MEANS)
        manifest = json.loads((path / "manifest.json").read_text())
        for key, value in (
            ("features", "other-v9"),
            ("hidden", [8, 5]),
            ("calibrated", 1),
        ):
            (path / "manifest.json").write_text(json.dumps({**manifest, key: value}))
            with self.subTest(key), self.assertRaises(ValueError):
                network.load_model(path)
        (path / "manifest.json").write_text(json.dumps(manifest))
        weights = bytearray((path / "weights.f32").read_bytes())
        weights[0] ^= 1
        (path / "weights.f32").write_bytes(weights)
        with self.assertRaises(ValueError):
            network.load_model(path)


class TrainTests(TorchTestCase):
    def test_training_learns_and_repeats_exactly(self) -> None:
        rows, select = self.rows(20), self.rows(6, "select", 100)
        table = scoring.RateTable.from_rows(rows)
        base = scoring.cell_log_losses(
            select, lambda batch: scoring.table_deal_in(table, batch)
        )
        settings = training.TrainingSettings(
            (16,), 7, updates=60, evaluate_every=20, batch=256
        )

        def run():
            return training.train(
                rows, settings, lambda net: scoring.selection_score(net, select, base)
            )

        net, history = run()
        again, repeated = run()
        self.assertEqual(history, repeated)
        for a, b in zip(net.parameters(), again.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        best = min(record["select"] for record in history)
        self.assertEqual(scoring.selection_score(net, select, base), best)

    def test_limits_stop_the_run(self) -> None:
        rows = self.rows(2)
        settings = training.TrainingSettings((), 1, updates=4, evaluate_every=2)
        with self.assertRaises(TimeoutError):
            training.train(rows, settings, lambda net: 1.0, deadline=0.0)
        with self.assertRaises(FloatingPointError):
            training.train(rows, settings, lambda net: float("nan"))

    def test_the_best_evaluation_is_returned(self) -> None:
        rows = self.rows(2)
        scores, seen = iter([3.0, 1.0, 2.0]), []

        def evaluate(net) -> float:
            seen.append([p.clone() for p in net.parameters()])
            return next(scores)

        settings = training.TrainingSettings((), 1, updates=6, evaluate_every=2)
        net, history = training.train(rows, settings, evaluate)
        self.assertEqual([h["select"] for h in history], [3.0, 1.0, 2.0])
        for a, b in zip(net.parameters(), seen[1], strict=True):
            self.assertTrue(torch.equal(a, b))


class CalibrationTests(TorchTestCase):
    def test_predictions_match_the_counts_in_every_cell(self) -> None:
        rows = self.rows(80)
        net = network.DealInNetwork(())
        before = [p.clone() for p in net.state_dict().values()]
        fitted = calibration.calibrate(net, rows)
        self.assertFalse(net.calibrated)
        for a, b in zip(before, net.state_dict().values(), strict=True):
            self.assertTrue(torch.equal(a, b))
        table = scoring.RateTable.from_rows(rows)
        edges = [[] for _ in scoring.CELLS]

        def ratios(model) -> dict[str, torch.Tensor]:
            total = scoring.statistics(
                model, NetworkTests.MEANS, table, edges, rows
            ).sum(0)
            return {
                name: total[:, scoring.STATISTICS[f"{name}predicted"]]
                / total[:, scoring.STATISTICS[f"{name}hits"]]
                for name in ("", "shape_", "band_")
            } | {
                "tenpai": (
                    total[3:, scoring.STATISTICS["tenpai_predicted"]]
                    / total[3:, scoring.STATISTICS["tenpai_hits"]]
                )
            }

        self.assertGreater(float((ratios(net)[""] - 1).abs().max()), 0.5)
        after = ratios(fitted)
        # 外れ牌は間引いて使うので、完全には一致しない。
        for name, limit in (
            ("", 0.1),
            ("shape_", 0.15),
            ("band_", 0.15),
            ("tenpai", 0.02),
        ):
            self.assertLess(float((after[name] - 1).abs().max()), limit, name)
        repeated = calibration.calibrate(net, rows)
        self.assertTrue(
            torch.equal(fitted.shape_calibration, repeated.shape_calibration)
        )
        with self.assertRaises(ValueError):
            calibration.calibrate(fitted, rows)

    def test_impossible_shapes_stay_impossible(self) -> None:
        log = torch.tensor([[0.0, 1.0, -torch.inf, 0.5, 0.2, -torch.inf]])
        values = torch.tensor([[1.0, 9.0, -1.0, 0.0, 9.0, 0.7, 0.3, -0.2]])
        total = torch.tensor([0.5])
        result = network.shift_shapes(log.log_softmax(-1), values, total).exp()
        self.assertEqual(result[0, [2, 5]].tolist(), [0.0, 0.0])
        self.assertAlmostEqual(float(result.sum()), 1.0, places=6)

    def test_many_expected_waits_lower_every_tile(self) -> None:
        # 34種のうち2種と20種が、どれも1割ずつロンされそうな時。
        log = torch.full((2, 34, 6), -torch.inf)
        log[..., 0] = 0.0
        for row, count in enumerate((2, 20)):
            log[row, :count, 0] = math.log(0.9)
            log[row, :count, 1] = math.log(0.1)
        total = network.log_wait_total(log)
        self.assertAlmostEqual(float(total[0].exp()), 0.2, places=5)
        self.assertAlmostEqual(float(total[1].exp()), 2.0, places=5)
        values = torch.tensor([0.0] * 5 + [1.0, -1.0, 0.0])
        rate = network.shift_shapes(log, values, total.unsqueeze(1))[..., 1].exp()
        self.assertGreater(float(rate[0, 0]), 0.1)
        self.assertLess(float(rate[1, 0]), 0.1)
        plain = torch.tensor([0.0] * 5 + [1.0, 0.0, 0.0])
        same = network.shift_shapes(log, plain, total.unsqueeze(1))
        self.assertTrue(torch.allclose(same.exp(), log.exp()))

    def test_an_excluded_tile_never_moves_the_others(self) -> None:
        # 確実にロンされない牌の内部の予測だけを変える。
        net = network.DealInNetwork(())
        net.calibrated = True
        net.shape_calibration[:, 6:] = torch.tensor([-1.0, 0.5])
        rows = self.rows(1).rows[:8]
        possible = training.column(rows, "possible").clone()
        possible[:, 3] = 0
        possible[:, 4] = 31
        hidden = net.embed(training.column(rows, "features"))
        before = net.shape_log_probabilities(hidden, possible)
        with torch.no_grad():
            net.shapes.bias.view(34, -1)[3, 1:] += 5.0
        after = net.shape_log_probabilities(hidden, possible)
        self.assertTrue(torch.equal(before, after))
        with torch.no_grad():
            net.shapes.bias.view(34, -1)[4, 1:] += 5.0
        moved = net.shape_log_probabilities(hidden, possible)
        self.assertFalse(torch.equal(before[:, 5:], moved[:, 5:]))


class ScoringTests(TorchTestCase):
    def test_statistics_match_a_direct_count(self) -> None:
        rows = self.rows(4)
        net = network.DealInNetwork((8,))
        table = scoring.RateTable.from_rows(rows)
        edges = scoring.group_edges(net, rows, scale=1.0, minimum=5.0)
        stats = scoring.statistics(net, NetworkTests.MEANS, table, edges, rows)
        hits = [[0] * 15 for _ in range(4)]
        rounds = [[set() for _ in range(15)] for _ in range(4)]
        for index, row in enumerate(rows.rows):

            def part(name, row=row):
                return row[slice(*ROW_COLUMNS[name])].tolist()

            cell = part("layer")[0] * 3 + part("turn_band")[0]
            for used, label in zip(part("discardable"), part("label"), strict=True):
                if used and 1 <= label <= 5:
                    hits[index // 60][cell] += 1
                    rounds[index // 60][cell].add(part("round")[0])
        self.assertEqual(
            stats[:, :, scoring.STATISTICS["hits"]].squeeze(-1).tolist(), hits
        )
        self.assertEqual(
            stats[:, :, scoring.STATISTICS["rounds"]].squeeze(-1).tolist(),
            [[len(x) for x in game] for game in rounds],
        )
        total = stats.sum(0)
        for parts, whole in (
            ("group_hits", "hits"),
            ("group_predicted", "predicted"),
            ("shape_hits", "hits"),
            ("shape_predicted", "predicted"),
        ):
            self.assertTrue(
                torch.allclose(
                    total[:, scoring.STATISTICS[parts]].sum(1),
                    total[:, scoring.STATISTICS[whole]].squeeze(-1),
                )
            )
        # 各組の予測の合計は、区分の中でほぼ等しい。
        for cell, inner in enumerate(edges):
            groups = total[cell, scoring.STATISTICS["group_predicted"]][
                : len(inner) + 1
            ]
            self.assertLess(float(groups.max() - groups.min()), 2.0)

    def test_group_count_follows_the_expected_hits(self) -> None:
        rows = self.rows(4)
        net = network.DealInNetwork(())
        few = scoring.group_edges(net, rows, scale=1.0, minimum=1e9)
        many = scoring.group_edges(net, rows, scale=1.0, minimum=1e-9)
        self.assertEqual({len(edges) for edges in few}, {0})
        self.assertEqual({len(edges) for edges in many}, {4})

    def test_references_match_a_direct_count(self) -> None:
        rows = self.rows(4)
        net = network.DealInNetwork((8,))
        with torch.no_grad():
            probability = scoring.network_deal_in(net, rows.rows)
        used = training.column(rows.rows, "discardable").bool()
        label = training.column(rows.rows, "label")
        cell = training.column(rows.rows, "layer") == 1
        cell &= training.column(rows.rows, "turn_band") == 2
        pairs = [
            (p, 1 <= x <= 5)
            for p, x in zip(
                probability[cell][used[cell]].tolist(),
                label[cell][used[cell]].tolist(),
                strict=True,
            )
        ]
        high = [p for p, hit in pairs if hit]
        low = [p for p, hit in pairs if not hit]
        expected = sum((a > b) + (a == b) / 2 for a in high for b in low)
        self.assertAlmostEqual(
            scoring.rank_quality(net, rows)[5], expected / len(high) / len(low)
        )
        table = scoring.RateTable.from_rows(rows)
        edges = [[] for _ in scoring.CELLS]
        total = scoring.statistics(net, NetworkTests.MEANS, table, edges, rows).sum(
            (0, 1)
        )
        red = [i for i, tile in enumerate(DEAL_IN_TILES) if tile.is_red]
        used37 = training.column(rows.rows, "discardable37")
        actual = [
            float(values[9:].sum())
            for row, values in zip(rows.ron_row.tolist(), rows.ron_values, strict=True)
            if int(values[0]) in red and used37[row, int(values[0])]
        ]
        self.assertEqual(float(total[scoring.STATISTICS["red_hits"]]), len(actual))
        self.assertAlmostEqual(
            float(total[scoring.STATISTICS["red_points"]]), sum(actual), places=2
        )

    def stats(self, **changes):
        """40対局、どの区分も全基準を満たす合計。`changes`で副露1・1〜6巡目だけ変える。"""
        good = {
            "tiles": 1000, "hits": 50, "predicted": 50, "loss": 100, "base_loss": 120,
            "rounds": 10, "rows": 200, "tenpai_hits": 40, "tenpai_predicted": 40,
            "tenpai_loss": 60, "tenpai_base_loss": 80, "group_hits": 10,
            "group_predicted": 10, "shape_hits": 10, "shape_predicted": 10,
            "band_hits": 8, "band_predicted": 8, "points_error": 1,
            "base_points_error": 2, "all_tiles_hits": 100, "all_tiles_predicted": 100,
        }  # fmt: skip
        width = max(s.stop for s in scoring.STATISTICS.values())
        stats = torch.zeros(40, 15, width, dtype=torch.float64)
        for name, value in good.items():
            stats[:, :, scoring.STATISTICS[name]] = float(value)
        for name, value in changes.items():
            stats[:, 3, scoring.STATISTICS[name]] = torch.as_tensor(
                value, dtype=torch.float64
            )
        return stats

    def judge(self, **changes):
        return scoring.judge(self.stats(**changes), [[0.1] * 4] * 15, samples=200)

    def test_each_criterion_withholds_only_its_cell(self) -> None:
        self.assertTrue(all(cell["provided"] for cell in self.judge().values()))
        noisy = torch.tensor([[10.0], [90.0]] * 20)
        for check, changes in {
            "count": {"rounds": 2},
            "deal_in_loss": {"loss": 121},
            "deal_in_ratio": {"predicted": 56},
            "groups": {"group_predicted": [7.0, 13.0, 10.0, 10.0, 10.0]},
            "tenpai": {"tenpai_predicted": 35},
        }.items():
            with self.subTest(check):
                result = self.judge(**changes)
                failed = [n for n, cell in result.items() if not cell["provided"]]
                self.assertEqual(failed, ["open1/01-06"])
                checks = result["open1/01-06"]["checks"]
                self.assertEqual([c for c, ok in checks.items() if not ok], [check])
        # 合計は合っていても、対局ごとのばらつきが大きければ区間が外れる。
        cell = self.judge(hits=noisy)["open1/01-06"]
        self.assertAlmostEqual(cell["deal_in"]["ratio"], 1.0)
        self.assertFalse(cell["checks"]["deal_in_ratio"])
        # 損失の差が偶然の範囲なら、良いとはみなさない。
        cell = self.judge(loss=torch.tensor([[80.0], [158.0]] * 20))["open1/01-06"]
        self.assertFalse(cell["checks"]["deal_in_loss"])

    def test_breakdown_and_points_are_judged_separately(self) -> None:
        bad = self.judge(shape_predicted=[14.0, 6.0, 10.0, 10.0, 10.0])["open1/01-06"]
        self.assertTrue(bad["provided"])
        self.assertFalse(bad["breakdown_provided"])
        rare = self.judge(
            band_hits=[8.0] * 6 + [1.0], band_predicted=[8.0] * 6 + [3.0]
        )["open1/01-06"]
        self.assertTrue(rare["breakdown_provided"])
        self.assertEqual(rare["breakdown"]["band"][6]["status"], "unconfirmed")
        self.assertFalse(self.judge(points_error=3)["open1/01-06"]["points_provided"])

    def test_cells_without_hits_are_never_provided(self) -> None:
        cell = self.judge(hits=0, group_hits=0, rounds=0)["open1/01-06"]
        self.assertFalse(cell["provided"])
        self.assertFalse(cell["checks"]["groups"])


class ExperimentTests(TorchTestCase):
    def test_games_are_nested_and_even_over_days(self) -> None:
        days = [(day, [f"{day}-{i}" for i in range(50)]) for day in "abc"]
        picked = rows_tool.select_games(days, "TRAIN", 40)
        self.assertEqual(picked[:10], rows_tool.select_games(days, "TRAIN", 10))
        counts = [sum(day == d for day, _ in picked) for d in "abc"]
        self.assertEqual(counts, [14, 13, 13])
        with self.assertRaises(SystemExit):
            rows_tool.select_games(days, "TRAIN", 151)

    def test_calibration_games_follow_the_selection_games(self) -> None:
        days = [(day, [f"{day}-{i}" for i in range(50)]) for day in "abc"]
        with mock.patch.dict(rows_tool.GAMES, SELECT=10, CAL=40):
            select = rows_tool.picked_games(days, "SELECT")
            cal = rows_tool.picked_games(days, "CAL")
        self.assertEqual((len(select), len(cal)), (10, 40))
        self.assertEqual(select + cal, rows_tool.select_games(days, "SELECT", 50))

    def test_cal_rows_remember_where_they_start(self) -> None:
        before = rows_tool.row_rules("CAL")
        with mock.patch.dict(rows_tool.GAMES, SELECT=1_001):
            self.assertNotEqual(rows_tool.row_rules("CAL"), before)
            self.assertEqual(rows_tool.row_rules("CAL")["skip"], 1_001)

    def test_formal_rows_need_the_list_of_used_games(self) -> None:
        path = self.folder / "2026-12-27.zip"
        with zipfile.ZipFile(path, "w") as archive:
            index = {"date": "2026-12-27", "games": []}
            archive.writestr("games.json", json.dumps(index))
        out = ["--out", str(self.folder / "final")]
        with self.assertRaisesRegex(SystemExit, "--exclude is required"):
            experiment.main(["build", "--use", "FINAL", *out, str(path)])

    @unittest.skipUnless(sys.platform == "linux", "the tool records Linux usage")
    def test_formal_steps_reject_swapped_rows(self) -> None:
        def write(name, first, use, excluded=("used",)):
            return self.write(name, first, use, rehearsal=False, excluded=excluded)

        train, select = write("train", 0, "TRAIN"), write("select", 10, "SELECT")
        cal, runs = write("cal", 20, "CAL"), self.folder / "runs"
        freeze = self.folder / "freeze.json"
        settings = training.TrainingSettings((), 1, updates=2, evaluate_every=1)
        with mock.patch.object(experiment, "_settings", return_value=settings):
            experiment.main(
                ["train", "--train", str(train), "--select", str(select)]
                + ["--out", str(runs)]
            )

        def run_freeze(**changes: Path) -> None:
            paths = {"train": train, "select": select, "cal": cal} | changes
            options = [x for k, v in paths.items() for x in (f"--{k}", str(v))]
            experiment.main(
                ["freeze", *options, "--runs", str(runs), "--out", str(freeze)]
            )

        for message, changes in (
            ("other SELECT rows", {"select": write("select-b", 30, "SELECT")}),
            ("other TRAIN rows", {"train": write("train-b", 40, "TRAIN")}),
            ("SELECT and CAL overlap", {"cal": write("cal-b", 13, "CAL")}),
            ("different excluded", {"cal": write("cal-c", 20, "CAL", ("x",))}),
        ):
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                run_freeze(**changes)
        self.assertFalse(freeze.exists())
        run_freeze()

        def judge(rows: Path) -> None:
            experiment.main(
                ["judge", "--freeze", str(freeze), "--runs", str(runs)]
                + ["--freeze-sha256", experiment.sha256(freeze)]
                + ["--rows", str(rows), "--out", str(self.folder / "result.json")]
            )

        for message, rows in (
            ("different excluded", write("final-a", 50, "FINAL", ("x",))),
            ("overlaps the development", write("final-b", 22, "FINAL")),
        ):
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                judge(rows)
        final = write("final", 60, "FINAL")
        marks = [freeze.with_suffix(x) for x in (".started", ".judged")]
        with experiment._start(*marks, ""):
            with self.assertRaisesRegex(SystemExit, "another judgement"):
                judge(final)
        judge(final)

    @unittest.skipUnless(sys.platform == "linux", "the tool records Linux usage")
    def test_a_game_used_elsewhere_is_never_judged(self) -> None:
        rows = self.write("rows", 0, excluded=("g2",))
        frozen = {
            "rehearsal": True,
            "sources": experiment._source_hashes(),
            "excluded_ids": ["g2"],
        }
        freeze = self.folder / "freeze.json"
        freeze.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(SystemExit, "used elsewhere"):
            experiment.main(
                ["judge", "--rehearsal", "--freeze", str(freeze), "--runs", "x"]
                + ["--freeze-sha256", experiment.sha256(freeze)]
                + ["--rows", str(rows), "--out", str(self.folder / "r.json")]
            )

    def test_rows_outlive_learning_changes_only(self) -> None:
        original = rows_tool.read_text_bytes
        for name, changed in (
            ("network", {"learning"}),
            ("features", {"lisjong"}),
            ("deal_in_rows", {"rows_tool"}),
        ):
            before = experiment._source_hashes()

            def text(path: Path, name=name) -> bytes:
                return original(path) + b"#" * (path.stem == name)

            with mock.patch.object(rows_tool, "read_text_bytes", text):
                after = experiment._source_hashes()
            self.assertEqual({k for k in before if before[k] != after[k]}, changed)

    def test_source_hashes_cover_the_native_library(self) -> None:
        import _lisjong_native

        before = experiment._source_hashes()
        entry = Path(_lisjong_native.__file__)
        files = entry.parent.iterdir() if entry.name == "__init__.py" else [entry]
        library = next(p for p in files if p.suffix in (".so", ".pyd"))
        original = rows_tool.sha256

        def changed(path: Path) -> str:
            return "0" * 64 if path == library else original(path)

        with mock.patch.object(rows_tool, "sha256", changed):
            after = experiment._source_hashes()
        self.assertEqual({k for k in before if before[k] != after[k]}, {"native"})

    def write(
        self,
        name: str,
        first: int,
        use: str = "TRAIN",
        *,
        rehearsal: bool = True,
        excluded: tuple[str, ...] = (),
    ) -> Path:
        path = self.folder / name
        info = {
            "use": use,
            "rehearsal": rehearsal,
            "excluded_ids": list(excluded),
            "sources": rows_tool.row_sources(),
            "rules": rows_tool.row_rules(use),
            "zips": {},
        }
        games = ((f"g{i}", synthetic_game(i)) for i in range(first, first + 4))
        write_rows(path, games, info)
        (path / "summary.json").write_text(json.dumps({"seconds": 1}))
        return path

    @unittest.skipUnless(sys.platform == "linux", "the tool records Linux usage")
    def test_a_freeze_is_judged_only_once(self) -> None:
        rows, other = self.write("rows", 0), self.write("other", 50)
        runs, freeze = self.folder / "runs", self.folder / "freeze.json"
        settings = training.TrainingSettings((), 1, updates=2, evaluate_every=1)
        common = ["--rehearsal", "--train", str(rows)]
        with mock.patch.object(experiment, "_settings", return_value=settings):
            experiment.main(["train", *common, "--out", str(runs)])
        experiment.main(["freeze", *common, "--runs", str(runs), "--out", str(freeze)])

        def judge(data: Path, out: str) -> None:
            experiment.main(
                ["judge", "--rehearsal", "--freeze", str(freeze), "--runs", str(runs)]
                + ["--freeze-sha256", experiment.sha256(freeze)]
                + ["--rows", str(data), "--out", str(self.folder / out)]
            )

        with (
            mock.patch.object(scoring, "judge", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            judge(rows, "crashed.json")
        with self.assertRaisesRegex(SystemExit, "other rows"):
            judge(other, "other.json")
        judge(rows, "result.json")
        for data in (rows, other):
            with self.assertRaisesRegex(SystemExit, "already judged"):
                judge(data, "again.json")

    @unittest.skipUnless(sys.platform == "linux", "the tool records Linux usage")
    def test_unreadable_games_are_recorded_and_limited(self) -> None:
        zips = []
        for number, day in enumerate(rows_tool.DAYS["TRAIN"]):
            path = self.folder / f"{day}.zip"
            games = [str(uuid.UUID(int=number * 10 + i)) for i in range(2)]
            with zipfile.ZipFile(path, "w") as archive:
                index = [
                    {"game_uuid": game, "player_count": 4, "players": []}
                    for game in games
                ]
                archive.writestr(
                    "games.json", json.dumps({"date": day, "games": index})
                )
                for game in games:
                    events = sample_events()
                    if game == games[0] and number == 0:
                        events.append({"type": "mystery"})
                    text = "\n".join(json.dumps(event) for event in events)
                    archive.writestr(
                        f"logs/{game}.jsonl.gz", gzip.compress(text.encode())
                    )
            zips.append(str(path))

        def build(out: str, *more: str) -> Path:
            path = self.folder / out
            options = ["--use", "TRAIN", "--workers", "2", "--out", str(path), *more]
            experiment.main(["build", "--rehearsal", *options, "--", *zips])
            return path

        with mock.patch.dict(rows_tool.GAMES, TRAIN=20):
            with mock.patch.object(rows_tool, "UNREADABLE_LIMIT", 0.5):
                path = build("loose")
            with self.assertRaisesRegex(SystemExit, "unreadable games"):
                build("strict")
        summary = json.loads((path / "summary.json").read_text())
        self.assertEqual(summary["games"], 19)
        self.assertEqual(sum(summary["unreadable"].values()), 1)
        self.assertNotIn("Error", next(iter(summary["unreadable"])))
        # 一覧にある対局は、選ぶ前に除く。
        listed = self.folder / "used.jsonl"
        listed.write_text(json.dumps({"game_id": str(uuid.UUID(int=0))}) + "\n")
        with mock.patch.dict(rows_tool.GAMES, TRAIN=19):
            path = build("excluded", "--exclude", str(listed))
        summary = json.loads((path / "summary.json").read_text())
        self.assertEqual((summary["games"], summary["excluded"]), (19, 1))
        self.assertEqual(summary["unreadable"], {})

    def test_conditions_match_the_protocol(self) -> None:
        self.assertEqual(
            experiment._settings(False),
            training.TrainingSettings((), 421_001, 14_000, 1_400, 4_096, 0.001),
        )
        self.assertEqual(
            rows_tool.GAMES,
            {"TRAIN": 16_000, "SELECT": 1_000, "CAL": 4_000, "FINAL": 4_000},
        )
        self.assertEqual(rows_tool.DAYS["FINAL"], ("2026-12-27",))


if __name__ == "__main__":
    unittest.main()
