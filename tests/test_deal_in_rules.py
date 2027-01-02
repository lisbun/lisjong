"""放銃率の公開情報の規則と出力（lisbun/lisjong#421）。"""

import dataclasses
import inspect
import math
import subprocess
import sys
import unittest

from lisjong.belief.opponent_activity import Action, Event, opponent_activity
from lisjong.candidate_boundary import FORBIDDEN_LISJONG_MODULES
from lisjong.deal_in.estimate import (
    DEAL_IN_TILES,
    CandidateDealIn,
    CandidateKind,
    DealInCandidate,
    DealInProbabilities,
    DealInStatus,
    ZeroReason,
)
from lisjong.deal_in.rules import (
    DealInPrediction,
    PredictionUnavailable,
    certain_ron_illegal_tile_types,
    estimate_opponent_deal_in,
    possible_shapes,
    remaining_draws,
)
from lisjong.policy_contract import (
    Discard,
    MeldKind,
    OwnHandState,
    PlayerPublicState,
    PolicyInput,
    PublicMeld,
    RiichiState,
    RoundState,
    Seat,
    Tile,
    TileCategory,
    TileType,
    Wind,
)

OPPONENT = Seat.SEAT_1
_SUITS = {
    "m": TileCategory.MANZU,
    "p": TileCategory.PINZU,
    "s": TileCategory.SOUZU,
    "z": TileCategory.HONOR,
}


def tiles(text: str) -> tuple[Tile, ...]:
    result, ranks = [], []
    for char in text:
        if char.isdigit():
            ranks.append(int(char))
            continue
        for rank in ranks:
            result.append(Tile(TileType(_SUITS[char], rank or 5), is_red=rank == 0))
        ranks = []
    return tuple(result)


def discard(text: str) -> DealInCandidate:
    return DealInCandidate(CandidateKind.DISCARD, tiles(text)[0])


ALL = tuple(DealInCandidate(CandidateKind.DISCARD, tile) for tile in DEAL_IN_TILES)


def policy_input(
    own: str = "1m2m3m406p789s11222z",
    *,
    river: tuple[tuple[str, bool], ...] = (("9m", False),),
    passed: tuple[str, ...] = (),
    riichi: RiichiState = RiichiState.NONE,
    melds: tuple[PublicMeld, ...] = (),
    dealer: Seat = Seat.SEAT_0,
) -> PolicyInput:
    """相手は席1。`passed`は相手の最後の打牌より後に席2が切った牌。"""
    river_discards = tuple(
        Discard(tiles(text)[0], tsumogiri, order, None)
        for order, (text, tsumogiri) in enumerate(river)
    )
    passed_discards = tuple(
        Discard(tiles(text)[0], False, len(river) + index, None)
        for index, text in enumerate(passed)
    )
    declared = len(river) - 1 if riichi is not RiichiState.NONE else None
    empty = PlayerPublicState(25000, (), (), RiichiState.NONE)
    return PolicyInput(
        self_seat=Seat.SEAT_0,
        round=RoundState(Wind.EAST, 1, dealer, 0, 0, tiles("4z"), 40),
        players=(
            empty,
            PlayerPublicState(25000, river_discards, melds, riichi, declared),
            PlayerPublicState(25000, passed_discards, (), RiichiState.NONE),
            empty,
        ),
        own_hand=OwnHandState(tiles(own), None),
    )


def activity(*actions: Action, opponent: Seat = OPPONENT):
    events = [Event(order, opponent, action) for order, action in enumerate(actions)]
    return opponent_activity(events, opponent, through=1000)


def prediction(
    *, tenpai: float = 0.4, dealer: bool = False, identity: str = "synthetic"
) -> DealInPrediction:
    """形と点数帯が牌ごとに違う、合成の予測。"""

    def normalized(values) -> tuple[float, ...]:
        values = [float(value) for value in values]
        return tuple(value / math.fsum(values) for value in values)

    return DealInPrediction(
        model_identity=identity,
        tenpai=tenpai,
        shapes=tuple(
            normalized([20 + index, 3, 2, 1 + index % 3, 1, 2]) for index in range(34)
        ),
        bands=tuple(
            tuple(
                normalized([1 + (row + shape + band) % 5 for band in range(7)])
                for shape in range(5)
            )
            for row in range(37)
        ),
        band_mean_points=(
            (2000.0, 3000.0, 4500.0, 6500.0, 9000.0, 12500.0, 24000.0)
            if dealer
            else (1300.0, 2500.0, 4200.0, 6000.0, 8000.0, 13000.0, 20000.0)
        ),
    )


def estimate(
    observed: PolicyInput,
    predicted=None,
    candidates=ALL,
    observed_activity=None,
):
    return estimate_opponent_deal_in(
        observed,
        OPPONENT,
        observed_activity or activity(Action.HAND),
        candidates,
        predicted or prediction(),
        decision_id="game-1/decision-1",
    )


def rows(result) -> dict[Tile, CandidateDealIn]:
    return {row.candidate.tile: row for row in result.candidates}


class ConsistencyTests(unittest.TestCase):
    def test_breakdowns_match_and_stay_below_tenpai(self) -> None:
        for riichi in (RiichiState.NONE, RiichiState.ACCEPTED):
            with self.subTest(riichi=riichi):
                result = estimate(policy_input(riichi=riichi))
                self.assertEqual(
                    result.tenpai, 1.0 if riichi is RiichiState.ACCEPTED else 0.4
                )
                positive = 0
                for row in result.candidates:
                    if row.probabilities is None:
                        continue
                    value = row.probabilities
                    self.assertAlmostEqual(math.fsum(value.shapes), value.deal_in)
                    self.assertAlmostEqual(math.fsum(value.bands), value.deal_in)
                    self.assertLessEqual(value.deal_in, result.tenpai + 1e-9)
                    positive += value.deal_in > 0
                self.assertGreater(positive, 20)

    def test_red_and_plain_five_share_shapes_but_not_bands(self) -> None:
        result = rows(estimate(policy_input()))
        plain, red = (result[tile].probabilities for tile in tiles("50s"))
        self.assertEqual(plain.shapes, red.shapes)
        self.assertNotEqual(plain.bands, red.bands)

    def test_impossible_shape_is_zero_without_moving_its_mass(self) -> None:
        # 判断者が8mを4枚持つので、7mを89から待つ形・68から待つ形はない。
        observed = policy_input("8888m123406p789s2z")
        row = rows(estimate(observed))[tiles("7m")[0]].probabilities
        predicted = prediction()
        self.assertGreater(row.shapes[0], 0.0)
        self.assertEqual(row.shapes[1:3], (0.0, 0.0))
        self.assertAlmostEqual(row.shapes[0], 0.4 * predicted.shapes[6][1])
        self.assertAlmostEqual(row.shapes[3], 0.4 * predicted.shapes[6][4])

    def test_invalid_predictions_are_rejected(self) -> None:
        good = prediction()
        with self.assertRaises(ValueError):
            dataclasses.replace(good, tenpai=1.2)
        with self.assertRaises(ValueError):
            dataclasses.replace(good, shapes=((0.5,) * 6,) * 34)
        with self.assertRaises(ValueError):
            dataclasses.replace(good, shapes=((float("nan"),) * 6,) * 34)
        # 子の帯の平均点を親へ使うと、範囲外の帯があるので拒否する。
        with self.assertRaises(ValueError):
            estimate(policy_input(dealer=OPPONENT), prediction())
        estimate(policy_input(dealer=OPPONENT), prediction(dealer=True))

    def test_output_rejects_inconsistent_values(self) -> None:
        with self.assertRaises(ValueError):
            DealInProbabilities((0.1,) + (0.0,) * 4, (0.2,) + (0.0,) * 6, 100.0)
        result = estimate(policy_input(), candidates=(discard("9p"),))
        with self.assertRaises(ValueError):
            dataclasses.replace(result, tenpai=0.0)
        with self.assertRaises(ValueError):
            dataclasses.replace(result, definition="deal-in-next-discard-v0")


class ZeroAndStatusTests(unittest.TestCase):
    def test_own_discard_and_passed_after_riichi_are_certain_zeros(self) -> None:
        observed = policy_input(
            river=(("9m", False), ("5s", False)),
            passed=("6p",),
            riichi=RiichiState.ACCEPTED,
        )
        result = rows(estimate(observed))
        for text, reason in (
            ("9m", ZeroReason.OWN_DISCARD),
            ("5s", ZeroReason.OWN_DISCARD),
            ("0s", ZeroReason.OWN_DISCARD),
            ("6p", ZeroReason.PASSED_AFTER_RIICHI),
        ):
            with self.subTest(tile=text):
                row = result[tiles(text)[0]]
                self.assertEqual(row.probabilities.deal_in, 0.0)
                self.assertIs(row.zero_reason, reason)
                self.assertTrue(row.zero_reason.is_certain)

    def test_tile_passed_since_the_last_discard_is_a_certain_zero(self) -> None:
        row = rows(estimate(policy_input(passed=("6p",))))[tiles("6p")[0]]
        self.assertEqual(row.probabilities.deal_in, 0.0)
        self.assertIs(row.zero_reason, ZeroReason.PASSED_SINCE_LAST_DISCARD)
        self.assertTrue(row.zero_reason.is_certain)

    def test_tile_passed_before_the_last_discard_is_not_zero(self) -> None:
        observed = policy_input(river=(("9m", False), ("1s", False)))
        players = list(observed.players)
        # 相手の2打目（order 1）より前に通った6p。
        players[1] = dataclasses.replace(
            players[1],
            discards=(
                players[1].discards[0],
                dataclasses.replace(players[1].discards[1], order=2),
            ),
        )
        players[2] = dataclasses.replace(
            players[2], discards=(Discard(tiles("6p")[0], False, 1, None),)
        )
        observed = dataclasses.replace(observed, players=tuple(players))
        row = rows(estimate(observed))[tiles("6p")[0]]
        self.assertIsNone(row.zero_reason)
        self.assertGreater(row.probabilities.deal_in, 0.0)

    def test_missing_history_never_creates_the_same_turn_zero(self) -> None:
        # 相手の打牌が欠けていれば、通った後に手が変わったかもしれない。
        observed = policy_input(passed=("6p",))
        six, own = tiles("6p")[0], tiles("9m")[0]
        gap = rows(estimate(observed, observed_activity=activity(Action.GAP)))
        self.assertIsNone(gap[six].zero_reason)
        self.assertGreater(gap[six].probabilities.deal_in, 0.0)
        self.assertIs(gap[own].zero_reason, ZeroReason.OWN_DISCARD)
        # 打牌と副露の数が合わない公開状態でも、判定不能をそのまま返す。
        players = list(observed.players)
        melds = tuple(
            PublicMeld(
                MeldKind.PON, tiles(f"{r}{r}{r}z"), Seat.SEAT_0, tiles(f"{r}z")[0]
            )
            for r in (5, 6, 7)
        )
        players[3] = dataclasses.replace(players[3], melds=melds)
        broken = dataclasses.replace(observed, players=tuple(players))
        with self.assertRaises(ValueError):
            remaining_draws(broken)
        unknown = PredictionUnavailable(DealInStatus.UNDETERMINED, "打牌の欠落")
        row = rows(estimate(broken, unknown, candidates=(discard("6p"),)))[six]
        self.assertIs(row.status, DealInStatus.UNDETERMINED)
        self.assertIsNone(row.probabilities)

    def test_last_discard_keeps_tiles_passed_in_the_same_turn(self) -> None:
        # 河底の役が付くので、役なしで通った牌も最後の打牌ではロンされ得る。
        six = tiles("6p")[0]
        for earlier, left in ((66, 1), (67, 0)):
            for riichi in (RiichiState.NONE, RiichiState.ACCEPTED):
                with self.subTest(left=left, riichi=riichi):
                    observed = policy_input(passed=("6p",), riichi=riichi)
                    players = list(observed.players)
                    shift = {
                        seat: tuple(
                            dataclasses.replace(d, order=d.order + earlier)
                            for d in players[seat].discards
                        )
                        for seat in (1, 2)
                    }
                    declared = earlier if riichi is RiichiState.ACCEPTED else None
                    players[1] = dataclasses.replace(
                        players[1],
                        discards=shift[1],
                        riichi_declaration_discard_order=declared,
                    )
                    players[2] = dataclasses.replace(players[2], discards=shift[2])
                    players[3] = dataclasses.replace(
                        players[3],
                        discards=tuple(
                            Discard(tiles("1z")[0], False, order, None)
                            for order in range(earlier)
                        ),
                    )
                    observed = dataclasses.replace(observed, players=tuple(players))
                    self.assertEqual(remaining_draws(observed), left)
                    zeros = certain_ron_illegal_tile_types(
                        observed, OPPONENT, history_complete=True
                    )
                    if riichi is RiichiState.ACCEPTED:
                        expected = ZeroReason.PASSED_AFTER_RIICHI
                    elif left:
                        expected = ZeroReason.PASSED_SINCE_LAST_DISCARD
                    else:
                        expected = None
                    self.assertIs(zeros.get(six.tile_type), expected)

    def test_unavailable_prediction_is_not_zero(self) -> None:
        for status in (DealInStatus.NOT_PROVIDED, DealInStatus.UNDETERMINED):
            with self.subTest(status=status):
                result = estimate(
                    policy_input(), PredictionUnavailable(status, "合成の理由")
                )
                self.assertIs(result.status, status)
                self.assertIsNone(result.tenpai)
                self.assertEqual(result.reason, "合成の理由")
                self.assertIsNone(result.model_identity)
                known = rows(result)[tiles("9m")[0]]
                self.assertIs(known.zero_reason, ZeroReason.OWN_DISCARD)
                unknown = rows(result)[tiles("9p")[0]]
                self.assertIs(unknown.status, status)
                self.assertIsNone(unknown.probabilities)

    def test_kakan_never_reuses_the_discard_probability(self) -> None:
        kakan = DealInCandidate(CandidateKind.KAKAN, tiles("2z")[0])
        result = estimate(policy_input(), candidates=(discard("2z"), kakan))
        self.assertIsNotNone(result.candidates[0].probabilities)
        self.assertIs(result.candidates[1].status, DealInStatus.CHANKAN_UNSUPPORTED)
        self.assertIsNone(result.candidates[1].probabilities)
        with self.assertRaises(ValueError):
            CandidateDealIn(
                kakan, DealInStatus.PROVIDED, result.candidates[0].probabilities
            )

    def test_fully_visible_tile_outside_own_hand_is_unavailable(self) -> None:
        # 赤5pは判断者の手牌にあるので切れる。赤5sは相手の河にある。
        result = rows(estimate(policy_input(river=(("0s", False),))))
        self.assertIsNotNone(result[tiles("0p")[0]].probabilities)
        self.assertIs(result[tiles("0s")[0]].status, DealInStatus.TILE_UNAVAILABLE)
        self.assertIsNone(result[tiles("0s")[0]].probabilities)

    def test_kokushi_keeps_an_otherwise_impossible_honor_wait(self) -> None:
        remaining = [4] * 34
        remaining[33] = 0
        chun = TileType(TileCategory.HONOR, 7)
        self.assertEqual(
            possible_shapes(chun, remaining, has_melds=False, zeros=()),
            (False, False, False, False, True),
        )
        self.assertFalse(
            any(possible_shapes(chun, remaining, has_melds=True, zeros=()))
        )
        remaining[0] = 0
        self.assertFalse(
            any(possible_shapes(chun, remaining, has_melds=False, zeros=()))
        )

    def test_a_ryanmen_is_impossible_when_its_other_side_is_safe(self) -> None:
        def shapes(text: str, *safe: str) -> tuple[bool, ...]:
            return possible_shapes(
                tiles(text)[0].tile_type,
                [4] * 34,
                has_melds=True,
                zeros={tiles(other)[0].tile_type for other in safe},
            )

        rest = (True, True, True)
        # 78mの9mは、6mが現物なら振聴。45sの6sと78sの6sは、3sと9sで別々に決まる。
        self.assertEqual(shapes("9m"), (True, False, False, True, True))
        self.assertEqual(shapes("9m", "6m"), (False, False, False, True, True))
        self.assertEqual(shapes("6s", "3s"), (False, True, *rest))
        self.assertEqual(shapes("6s", "9s"), (True, False, *rest))
        self.assertEqual(shapes("6s", "3s", "9s"), (False, False, *rest))
        # 辺張（12の3、89の7）に反対側の牌はない。
        self.assertEqual(shapes("3p", "6p"), (True, False, *rest))
        self.assertEqual(shapes("7p", "4p"), (False, True, *rest))
        # 違う色と、両面の反対側でない牌は関係しない。
        self.assertEqual(shapes("6s", "3m", "9p", "4s", "5s"), (True, True, *rest))

    def test_the_output_has_no_ryanmen_through_a_safe_tile(self) -> None:
        for observed, reason in (
            (policy_input(river=(("6p", False),)), "own discard"),
            (policy_input(passed=("6p",), riichi=RiichiState.ACCEPTED), "riichi"),
            (policy_input(passed=("6p",)), "same turn"),
        ):
            with self.subTest(reason=reason):
                shapes = rows(estimate(observed))[tiles("9p")[0]].probabilities.shapes
                self.assertEqual(shapes[0], 0.0)
                self.assertGreater(shapes[4], 0.0)
        # 記録に欠落があれば、同巡に通った牌は反対側の根拠にも使わない。
        gap = estimate(
            policy_input(passed=("6p",)), observed_activity=activity(Action.GAP)
        )
        self.assertGreater(rows(gap)[tiles("9p")[0]].probabilities.shapes[0], 0.0)


class OpeningHandTests(unittest.TestCase):
    RIVER = (("9m", True), ("9s", True))

    def test_all_tsumogiri_from_the_start_is_zero_with_its_own_reason(self) -> None:
        for predicted in (
            prediction(),
            PredictionUnavailable(DealInStatus.NOT_PROVIDED, "モデルなし"),
        ):
            result = estimate(
                policy_input(river=self.RIVER),
                predicted,
                observed_activity=activity(Action.TSUMOGIRI, Action.TSUMOGIRI),
            )
            self.assertIs(result.status, DealInStatus.PROVIDED)
            self.assertEqual(result.tenpai, 0.0)
            row = rows(result)[tiles("9p")[0]]
            self.assertEqual(row.probabilities.deal_in, 0.0)
            self.assertIs(row.zero_reason, ZeroReason.OPENING_HAND_UNCHANGED)
            self.assertFalse(row.zero_reason.is_certain)
            # 現物はルール上の確実な0のまま区別する。
            self.assertIs(
                rows(result)[tiles("9m")[0]].zero_reason, ZeroReason.OWN_DISCARD
            )

    def test_undetermined_is_not_replaced_by_the_opening_zero(self) -> None:
        result = estimate(
            policy_input(river=self.RIVER),
            PredictionUnavailable(DealInStatus.UNDETERMINED, "未知の形式"),
            observed_activity=activity(Action.TSUMOGIRI, Action.TSUMOGIRI),
        )
        self.assertIs(result.status, DealInStatus.UNDETERMINED)
        self.assertEqual(result.reason, "未知の形式")
        self.assertIsNone(result.tenpai)
        row = rows(result)[tiles("9p")[0]]
        self.assertIs(row.status, DealInStatus.UNDETERMINED)
        self.assertIsNone(row.probabilities)
        # ルール上の確実な0は、予測がなくても残す。
        self.assertIs(rows(result)[tiles("9m")[0]].zero_reason, ZeroReason.OWN_DISCARD)

    def test_opponent_who_has_not_acted_keeps_the_dealt_hand(self) -> None:
        result = estimate(policy_input(river=()), observed_activity=activity())
        row = rows(result)[tiles("9p")[0]]
        self.assertIs(row.zero_reason, ZeroReason.OPENING_HAND_UNCHANGED)
        gap = estimate(policy_input(river=()), observed_activity=activity(Action.GAP))
        self.assertIsNone(rows(gap)[tiles("9p")[0]].zero_reason)

    def test_any_change_or_gap_returns_to_the_normal_prediction(self) -> None:
        pon = PublicMeld(MeldKind.PON, tiles("777z"), Seat.SEAT_3, tiles("7z")[0])
        cases = {
            "手出し": (
                policy_input(river=(("9m", True), ("9s", False))),
                activity(Action.TSUMOGIRI, Action.HAND),
            ),
            "鳴き": (
                policy_input(river=self.RIVER, melds=(pon,)),
                activity(Action.TSUMOGIRI, Action.CALL, Action.TSUMOGIRI),
            ),
            "立直": (
                policy_input(river=self.RIVER, riichi=RiichiState.ACCEPTED),
                activity(Action.TSUMOGIRI, Action.REACH, Action.TSUMOGIRI),
            ),
            "欠測": (
                policy_input(river=self.RIVER),
                activity(Action.TSUMOGIRI, Action.GAP, Action.TSUMOGIRI),
            ),
            "途中からのツモ切り": (
                policy_input(river=(("9m", False),) + (("9s", True),) * 2),
                activity(Action.HAND, *(Action.TSUMOGIRI,) * 2),
            ),
        }
        for name, (observed, observed_activity) in cases.items():
            with self.subTest(name):
                result = estimate(observed, observed_activity=observed_activity)
                row = rows(result)[tiles("9p")[0]]
                self.assertIsNone(row.zero_reason)
                self.assertGreater(row.probabilities.deal_in, 0.0)

    def test_activity_contradicting_the_public_state_is_rejected(self) -> None:
        stale = activity(Action.TSUMOGIRI)
        for observed in (
            policy_input(river=self.RIVER),
            policy_input(river=(("9m", False),)),
        ):
            with self.assertRaises(ValueError):
                estimate(observed, observed_activity=stale)
        with self.assertRaises(ValueError):
            estimate(
                policy_input(),
                observed_activity=activity(Action.HAND, opponent=Seat.SEAT_2),
            )


class InformationBoundaryTests(unittest.TestCase):
    def test_inference_modules_never_load_truth_modules(self) -> None:
        code = (
            "import sys, lisjong.deal_in, lisjong.deal_in.estimate, "
            "lisjong.deal_in.rules\n"
            "forbidden = " + repr(FORBIDDEN_LISJONG_MODULES) + "\n"
            "loaded = [name for name in sys.modules "
            "if any(name == f or name.startswith(f + '.') for f in forbidden)]\n"
            "assert not loaded, loaded\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_truth_is_forbidden_for_policy_candidates(self) -> None:
        self.assertIn("lisjong.deal_in.truth", FORBIDDEN_LISJONG_MODULES)

    def test_estimator_accepts_only_public_inputs(self) -> None:
        self.assertEqual(
            tuple(inspect.signature(estimate_opponent_deal_in).parameters),
            (
                "policy_input",
                "opponent",
                "activity",
                "candidates",
                "prediction",
                "decision_id",
            ),
        )

    def test_belief_package_still_exports_the_exact_builder(self) -> None:
        from lisjong.belief import exact_hand_belief_with_waits
        from lisjong.belief.exact_wait_ground_truth import (
            exact_hand_belief_with_waits as original,
        )

        self.assertIs(exact_hand_belief_with_waits, original)


if __name__ == "__main__":
    unittest.main()
