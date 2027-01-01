"""#326: R1-public-call encodingと、dataset payload・学習callback。実験dataは使わない。"""

import importlib.util
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import candidate_fixtures as cf
import learning_fixtures as fixtures
from test_learning_l2a_scorer import _call, _chi, _l2a_teacher, _pon, _v2_rows

from lisjong.hand_evaluation import calculate_shanten
from lisjong.learning import l2a_encoding as encoding_module
from lisjong.learning.errors import CandidateFeatureError, LearnedPolicyError
from lisjong.learning.features import FEATURE_DIMENSION
from lisjong.learning.l2a_dataset import (
    iter_l2a_dataset_payload,
    publish_l2a_dataset,
    read_l2a_dataset,
)
from lisjong.learning.l2a_encoding import (
    ENCODING_R1,
    ENCODING_R1_PUBLIC_CALL,
    R1_ENCODING_DIMENSION,
    R1_PUBLIC_CALL_BLOCK_OFFSETS,
    PublicSituationMode,
    l2a_encoding,
    public_call_analysis,
    public_situation_mode,
)
from lisjong.learning.source_record import (
    POLICY_SOURCE_RECORD_SCHEMA_V2,
    open_source_record,
)
from lisjong.policies import placement_aware_speed_call as teacher
from lisjong.policy_contract import (
    ChiAction,
    PassAction,
    PonAction,
    Seat,
)
from lisjong.policy_contract.meld import MeldKind, PublicMeld
from lisjong.policy_contract.wind import Wind

_HAS_TORCH = importlib.util.find_spec("torch") is not None
FROZEN_R1_FINGERPRINT = (
    "732ca9550252592768c898c71c6222c14b086865ab6f8ee86956e3ceba99917f"
)
"""#318の凍結R1（A）のmanifestがbindするR1 fingerprint。"""


def _tile(spec):
    return cf.hand(spec)[0]


def _with_melds(decision, *melds):
    players = list(decision.input.players)
    players[0] = replace(players[0], melds=melds)
    return replace(decision, input=replace(decision.input, players=tuple(players)))


def _pon_meld(spec, kind=MeldKind.PON):
    tile = _tile(spec)
    if kind is MeldKind.ANKAN:
        return PublicMeld(
            kind=kind, tiles=(tile,) * 4, from_seat=None, called_tile=None
        )
    return PublicMeld(
        kind=kind, tiles=(tile,) * 3, from_seat=Seat.SEAT_2, called_tile=tile
    )


def _with_round(decision, **values):
    value = decision.input
    return replace(decision, input=replace(value, round=replace(value.round, **values)))


def _with_scores(decision, scores):
    players = tuple(
        replace(player, score=score)
        for player, score in zip(decision.input.players, scores, strict=True)
    )
    return replace(decision, input=replace(decision.input, players=players))


def _decisions():
    """門前・赤ドラ・暗槓・副露（字牌・route不成立）・清一色の反応判断。"""
    red = _with_round(
        _call(
            "340m2340p255678s",
            _chi("2m", ("3m", "4m")),
            _chi("5m", ("3m", "4m")),
            _chi("1p", ("2p", "3p")),
            _pon("5s"),
        ),
        dora_indicators=(_tile("4p"), _tile("4s")),
    )
    ankan = _with_melds(
        _call("1122m3344p55s", _pon("1m"), _chi("3m", ("1m", "2m"))),
        _pon_meld("9p", MeldKind.ANKAN),
    )
    honor = _with_melds(
        _call("123m456p78s13z", _chi("6s", ("7s", "8s")), _chi("9s", ("7s", "8s"))),
        _pon_meld("2z"),
    )
    no_route = _with_melds(
        _call("234s567p8m", _chi("4p", ("5p", "6p"))),
        _pon_meld("1m"),
        _pon_meld("9p"),
    )
    return {
        "closed": _call(
            "23m456p789s11223z", _chi("1m", ("2m", "3m")), _chi("4m", ("2m", "3m"))
        ),
        "chiitoitsu": _call("1122m3344p5566s7z", _pon("1m"), _pon("5s")),
        "red_dora": red,
        "ankan": ankan,
        "honor": honor,
        "no_route": no_route,
        "chinitsu": _call(
            "1112345678999m", _chi("2m", ("1m", "3m")), _pon("9m"), _pon("1m")
        ),
    }


def _teacher_values(policy_input, action):
    """教師C0のhelperで同じ量を求める（test側だけの対応確認）。"""
    concealed = policy_input.own_hand.concealed_tiles
    melds = teacher._own_meld_tiles(policy_input)
    dora = policy_input.round.dora_indicators
    if teacher._is_closed_hand(policy_input):
        current = calculate_shanten(concealed)
    else:
        routes = teacher._compatible_routes(melds)
        current = (
            teacher._best_route_evaluation(concealed, melds, routes, dora)[0]
            if routes
            else None
        )
    if isinstance(action, PassAction):
        routes = teacher._compatible_routes(melds)
        joint = (
            teacher._best_route_evaluation(concealed, melds, routes, dora)
            if routes
            else None
        )
    else:
        call_melds = (*melds, *action.consumed_tiles, action.called_tile)
        routes = teacher._compatible_routes(call_melds)
        hands = teacher._post_call_stable_hands(concealed, action)
        joint = (
            min(
                (
                    teacher._best_route_evaluation(hand, call_melds, routes, dora)
                    for hand in hands
                ),
                key=lambda item: (item[0], -item[1]),
            )
            if routes and hands
            else None
        )
    return current, joint


class EncodingTests(unittest.TestCase):
    def test_identity_layout_and_r1_prefix(self):
        self.assertEqual(ENCODING_R1.fingerprint, FROZEN_R1_FINGERPRINT)
        self.assertEqual(ENCODING_R1_PUBLIC_CALL.dimension, R1_ENCODING_DIMENSION + 11)
        self.assertEqual(l2a_encoding("r1-public-call"), ENCODING_R1_PUBLIC_CALL)
        self.assertNotEqual(ENCODING_R1_PUBLIC_CALL.identity, ENCODING_R1.identity)
        self.assertEqual(
            ENCODING_R1_PUBLIC_CALL.specification["base"], ENCODING_R1.block()
        )
        for decision in _decisions().values():
            base = ENCODING_R1.encode(decision)
            extended = ENCODING_R1_PUBLIC_CALL.encode(decision)
            self.assertEqual(base.actions, extended.actions)
            for short, long in zip(base.vectors, extended.vectors, strict=True):
                self.assertEqual(long[:R1_ENCODING_DIMENSION], short)

    def test_values_match_teacher_helpers(self):
        for name, decision in _decisions().items():
            actions = tuple(
                a
                for a in decision.legal_actions
                if isinstance(a, (PassAction, ChiAction, PonAction))
            )
            values = public_call_analysis(decision.input, actions)
            for action, value in zip(actions, values, strict=True):
                current, joint = _teacher_values(decision.input, action)
                with self.subTest(fixture=name, action=action):
                    self.assertEqual(value.current_shanten, current)
                    self.assertEqual(
                        (value.joint_route_shanten, value.joint_route_value),
                        (None, None) if joint is None else joint,
                    )

    def test_closed_uses_special_forms_and_ankan_is_closed(self):
        decisions = _decisions()
        values = public_call_analysis(
            decisions["chiitoitsu"].input, decisions["chiitoitsu"].legal_actions
        )
        self.assertEqual(values[0].current_shanten, 0)  # 七対子聴牌
        self.assertGreater(values[0].joint_route_shanten, 0)
        ankan = decisions["ankan"]
        values = public_call_analysis(ankan.input, ankan.legal_actions)
        self.assertEqual(
            values[0].current_shanten,
            calculate_shanten(ankan.input.own_hand.concealed_tiles),
        )

    def test_route_failure_masks_and_improvement(self):
        decision = _decisions()["no_route"]
        vectors = ENCODING_R1_PUBLIC_CALL.encode(decision).vectors
        offsets = R1_PUBLIC_CALL_BLOCK_OFFSETS
        for vector in vectors:
            extra = vector[R1_ENCODING_DIMENSION:]
            for name in (
                "current_shanten",
                "joint_route_shanten",
                "shanten_improvement",
                "joint_route_value",
            ):
                self.assertEqual(extra[offsets[name] : offsets[name] + 2], (0.0, 0.0))
        decision = _decisions()["closed"]
        encoded = ENCODING_R1_PUBLIC_CALL.encode(decision)
        values = public_call_analysis(decision.input, encoded.actions)
        self.assertEqual(values[0].shanten_improvement, 0)  # Passは差の基準
        for vector, value in zip(encoded.vectors, values, strict=True):
            extra = vector[R1_ENCODING_DIMENSION:]
            base = offsets["shanten_improvement"]
            self.assertEqual(extra[base], 1.0)
            self.assertEqual(extra[base + 1], value.shanten_improvement / 13)
            if value.joint_route_shanten is not None and value is not values[0]:
                self.assertEqual(
                    value.shanten_improvement,
                    value.current_shanten - value.joint_route_shanten,
                )

    def test_kuikae_without_allowed_discard_is_masked(self):
        # 1mを23mでChiすると残る1m・4mはどちらも喰い替えで切れない。
        decision = _call("123m4m", _chi("1m", ("2m", "3m")))
        values = public_call_analysis(decision.input, decision.legal_actions)
        self.assertIsNone(values[1].joint_route_shanten)
        self.assertIsNone(values[1].joint_route_value)
        self.assertIsNone(values[1].shanten_improvement)

    def test_red_dora_and_chinitsu_values(self):
        hand = cf.hand("340m2340p255678s")
        dora = Counter({_tile("5p").tile_type: 1})
        tanyao = encoding_module._TANYAO_ROUTE
        # Tanyao 1 + 赤5m 1 + 赤5p 1 + 5pのドラ 1。
        self.assertEqual(encoding_module._yaku_route_value(tanyao, hand, (), dora), 4)
        manzu = encoding_module.M1_OPEN_ROUTES[1]
        chinitsu = cf.hand("1112345678999m")[:13]
        self.assertEqual(
            encoding_module._yaku_route_value(manzu, chinitsu, (), Counter()), 5
        )
        with_honor = cf.hand("111234567899m1z")
        self.assertEqual(
            encoding_module._yaku_route_value(manzu, with_honor, (), Counter()), 2
        )

    def test_same_minimum_shanten_takes_maximum_value(self):
        plain = cf.hand("234m456p678s2345s")
        red = cf.hand("234m456p678s2340s")
        best = encoding_module._best_yaku_route((plain, red), (), Counter())
        tanyao = encoding_module._TANYAO_ROUTE.usable_tile_types
        self.assertEqual(
            encoding_module._route_shanten(plain, tanyao),
            encoding_module._route_shanten(red, tanyao),
        )
        self.assertEqual(best[1], 2)  # Tanyao 1 + 赤5s

    def test_value_outside_range_fails_closed(self):
        decision = _decisions()["red_dora"]
        with (
            patch.object(encoding_module, "MAX_ROUTE_VALUE", 1),
            self.assertRaises(CandidateFeatureError),
        ):
            ENCODING_R1_PUBLIC_CALL.encode(decision)

    def test_situation_mode_boundaries_match_teacher(self):
        base = _decisions()["closed"]
        cases = [
            (dict(round_wind=Wind.EAST, hand_number=4), (40000, 20000, 20000, 20000)),
            (dict(round_wind=Wind.SOUTH, hand_number=3), (40000, 20000, 20000, 20000)),
            (dict(round_wind=Wind.SOUTH, hand_number=4), (40000, 20000, 20000, 20000)),
            (dict(round_wind=Wind.SOUTH, hand_number=4), (30000, 30000, 20000, 20000)),
            (dict(round_wind=Wind.WEST, hand_number=1), (35000, 25000, 20000, 20000)),
            (dict(round_wind=Wind.SOUTH, hand_number=4), (10000, 30000, 30000, 14100)),
            (dict(round_wind=Wind.SOUTH, hand_number=4), (10000, 30000, 30000, 14000)),
            (dict(round_wind=Wind.SOUTH, hand_number=4), (10000, 30000, 30000, 10000)),
            (
                dict(round_wind=Wind.SOUTH, hand_number=4, dealer_seat=Seat.SEAT_0),
                (10000, 30000, 30000, 20000),
            ),
        ]
        expected = [
            PublicSituationMode.NORMAL,
            PublicSituationMode.NORMAL,
            PublicSituationMode.ALL_LAST_TOP_SPEED,
            PublicSituationMode.NORMAL,
            PublicSituationMode.ALL_LAST_TOP_SPEED,
            PublicSituationMode.ALL_LAST_LAST_VALUE,
            PublicSituationMode.NORMAL,
            PublicSituationMode.NORMAL,
            PublicSituationMode.NORMAL,
        ]
        offsets = R1_PUBLIC_CALL_BLOCK_OFFSETS
        for (round_values, scores), mode in zip(cases, expected, strict=True):
            round_values.setdefault("dealer_seat", Seat.SEAT_1)
            decision = _with_scores(_with_round(base, **round_values), scores)
            with self.subTest(round=round_values, scores=scores):
                self.assertEqual(public_situation_mode(decision.input), mode)
                self.assertEqual(teacher.situation_mode(decision.input).name, mode.name)
                for vector in ENCODING_R1_PUBLIC_CALL.encode(decision).vectors:
                    one_hot = vector[R1_ENCODING_DIMENSION:][
                        offsets["situation_mode"] : offsets["situation_mode"] + 3
                    ]
                    self.assertEqual(
                        one_hot,
                        tuple(float(m is mode) for m in PublicSituationMode),
                    )

    def test_features_ignore_teacher_and_legal_action_order(self):
        decision = _decisions()["red_dora"]
        shuffled = replace(
            decision,
            legal_actions=(decision.legal_actions[0], *decision.legal_actions[:0:-1]),
        )
        self.assertEqual(
            ENCODING_R1_PUBLIC_CALL.encode(decision).vectors,
            ENCODING_R1_PUBLIC_CALL.encode(shuffled).vectors,
        )


# --- dataset / training ---------------------------------------------------------


def _write_split_source(root, purpose="SCIENTIFIC"):
    games = []
    decisions = (cf.discard_decision(cf.SECOND_NEAR_HAND), *_decisions().values())
    for ordinal, split in enumerate(("TRAIN", "SELECT", "OFFLINE-EVAL")):
        seed = 100 + ordinal
        rows = _v2_rows(
            decisions,
            game_ordinal=ordinal,
            seed=seed,
            split=split,
            teacher=_l2a_teacher,
        )
        games.append((split, seed, rows))
    fixtures.write_policy_source_record(
        root, games, schema=POLICY_SOURCE_RECORD_SCHEMA_V2, purpose=purpose
    )
    return open_source_record(root)


class DatasetPayloadTests(unittest.TestCase):
    def test_payload_rows_match_the_full_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write_split_source(root / "source")
            path = root / "dataset"
            publish_l2a_dataset(source, path, encoding=ENCODING_R1_PUBLIC_CALL)
            dataset = read_l2a_dataset(path)
            rows = list(iter_l2a_dataset_payload(path, splits=("SELECT",)))
            self.assertTrue(rows)
            self.assertEqual({item.row.split for item in rows}, {"SELECT"})
            width = ENCODING_R1_PUBLIC_CALL.dimension
            for item in rows:
                index = dataset.rows.index(item.row)
                context = dataset.context[
                    index * FEATURE_DIMENSION : (index + 1) * FEATURE_DIMENSION
                ]
                offset = item.row.candidate_offset * width
                candidates = dataset.candidates[
                    offset : offset + item.row.candidate_count * width
                ]
                self.assertEqual(item.context, context.tobytes())
                self.assertEqual(item.candidates, candidates.tobytes())


@unittest.skipUnless(_HAS_TORCH, "optional ML extra is not installed")
class EpochCallbackTests(unittest.TestCase):
    def test_callback_records_epochs_and_can_stop_before_publication(self):
        from lisjong.learning.l2a_training import L2aTrainingConfig, train_l2a_scorer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write_split_source(root / "source", purpose="DEVELOPMENT")
            publish_l2a_dataset(
                source,
                root / "dataset",
                encoding=ENCODING_R1_PUBLIC_CALL,
            )
            dataset = read_l2a_dataset(root / "dataset")
            config = L2aTrainingConfig(
                train_splits=("TRAIN",),
                select_splits=("SELECT",),
                epochs=2,
                batch_size=2,
            )
            seen = []
            artifact = train_l2a_scorer(
                dataset,
                config,
                root / "artifact",
                on_epoch=lambda *values: seen.append(values),
            )
            self.assertEqual([item[0] for item in seen], [1, 2])
            self.assertEqual(artifact.encoding, ENCODING_R1_PUBLIC_CALL)

            def stop(epoch, *_):
                raise LearnedPolicyError(f"budget at {epoch}")

            with self.assertRaisesRegex(LearnedPolicyError, "budget at 1"):
                train_l2a_scorer(dataset, config, root / "stopped", on_epoch=stop)
            self.assertFalse((root / "stopped").exists())


if __name__ == "__main__":
    unittest.main()
