"""判定に合格した区分だけを提供すること（lisbun/lisjong#421）。"""

import subprocess
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from test_deal_in_rules import (
    ALL,
    OPPONENT,
    activity,
    policy_input,
    prediction,
    rows,
    tiles,
)

from lisjong.belief.opponent_activity import Action
from lisjong.deal_in import provision
from lisjong.deal_in.estimate import DealInStatus, ZeroReason
from lisjong.deal_in.features import LAYERS, TURN_BANDS
from lisjong.policy_contract import MeldKind, PublicMeld, Seat


class ProvisionTests(unittest.TestCase):
    def setUp(self) -> None:
        made = replace(prediction(), model_identity=provision.ADOPTED_MODEL)
        self.model = SimpleNamespace(
            identity=provision.ADOPTED_MODEL, predict=mock.Mock(return_value=made)
        )

    def provide(self, public, *actions):
        return provision.provided_deal_in(
            self.model, public, OPPONENT, activity(*actions), ALL, decision_id="d"
        )

    def run_cell(self, layer: str, band: str, *actions):
        layer_number, band_number = LAYERS.index(layer), TURN_BANDS.index(band)
        with (
            mock.patch.object(provision, "layer_index", return_value=layer_number),
            mock.patch.object(provision, "turn_band_index", return_value=band_number),
        ):
            return self.provide(policy_input(), *(actions or (Action.HAND,)))

    def test_only_the_passed_cells_are_provided(self) -> None:
        every = {(layer, band) for layer in LAYERS for band in TURN_BANDS}
        results = {cell: self.run_cell(*cell) for cell in every}
        self.assertEqual(
            {c for c, r in results.items() if r.status is not DealInStatus.PROVIDED},
            {("open3", "13-")},
        )
        self.assertEqual(
            {c for c, r in results.items() if not r.breakdown_provided},
            {
                ("open1", "01-06"),
                ("open2", "07-12"),
                ("open2", "13-"),
                ("open3", "01-06"),
                ("open3", "07-12"),
                ("open3", "13-"),
            },
        )

    def test_a_failed_cell_has_no_number_except_certain_zeros(self) -> None:
        result = self.run_cell("open3", "13-")
        self.assertIs(result.status, DealInStatus.NOT_PROVIDED)
        self.assertTrue(result.reason)
        self.model.predict.assert_not_called()
        table = rows(result)
        self.assertIs(table[tiles("9m")[0]].zero_reason, ZeroReason.OWN_DISCARD)
        self.assertIsNone(table[tiles("5p")[0]].probabilities)

    def test_the_cell_comes_from_the_public_state(self) -> None:
        melds = tuple(
            PublicMeld(MeldKind.PON, tiles(t * 3 + "z"), Seat.SEAT_2, tiles(t + "z")[0])
            for t in "567"
        )
        river = tuple((text, False) for text in ("9m", "1p", "1s"))
        for count, breakdown in ((2, True), (3, False)):
            with self.subTest(melds=count):
                public = policy_input(river=river, melds=melds[:count])
                result = self.provide(public, *(Action.HAND,) * len(river))
                self.assertIs(result.status, DealInStatus.PROVIDED)
                self.assertIs(result.breakdown_provided, breakdown)

    def test_an_unjudged_model_is_rejected(self) -> None:
        self.model.identity = "deal-in:other"
        with self.assertRaisesRegex(ValueError, "judgement"):
            self.run_cell("riichi", "01-06")

    def test_a_gap_in_the_record_is_undetermined(self) -> None:
        result = self.run_cell("dama", "07-12", Action.HAND, Action.GAP)
        self.assertIs(result.status, DealInStatus.UNDETERMINED)
        self.assertFalse(result.breakdown_provided)

    def test_an_untouched_hand_is_zero_even_in_a_failed_cell(self) -> None:
        unchanged = policy_input(river=(("9m", True),))
        layer, band = LAYERS.index("open3"), TURN_BANDS.index("13-")
        with (
            mock.patch.object(provision, "layer_index", return_value=layer),
            mock.patch.object(provision, "turn_band_index", return_value=band),
        ):
            result = self.provide(unchanged, Action.TSUMOGIRI)
        self.assertIs(result.status, DealInStatus.PROVIDED)
        self.assertEqual(result.tenpai, 0.0)
        self.assertTrue(result.breakdown_provided)

    def test_it_needs_neither_truth_nor_torch(self) -> None:
        code = (
            "import sys, lisjong.deal_in.provision;"
            "bad = [m for m in sys.modules if m == 'torch'"
            " or m.startswith('lisjong.learning') or m.endswith("
            "('deal_in.truth', 'deal_in.examples', '_ground_truth'))];"
            "sys.exit(str(bad) if bad else 0)"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr.decode(errors="replace"))


if __name__ == "__main__":
    unittest.main()
