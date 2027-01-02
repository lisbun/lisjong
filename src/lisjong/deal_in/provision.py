"""判定で基準を満たした区分だけ、放銃率を提供する。表示側はここから受け取る。

合格した区分は、モデルの識別子と組にして固定する。識別子が違うモデルは、判定を受けて
いないので拒否する。標準ライブラリだけで動き、正解を扱うmoduleは読み込まない。
"""

from collections.abc import Iterable
from dataclasses import replace
from typing import Protocol

from lisjong.belief.opponent_activity import Activity
from lisjong.deal_in.estimate import DealInCandidate, DealInStatus, OpponentDealIn
from lisjong.deal_in.features import LAYERS, TURN_BANDS, layer_index, turn_band_index
from lisjong.deal_in.rules import (
    DealInPrediction,
    PredictionUnavailable,
    estimate_opponent_deal_in,
)
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.seat import Seat

ADOPTED_MODEL = (
    "deal-in:bb38b998b77737d9f82a3e277ece6d7298d4385ee7bcf7b36f9c5a155df23ec2"
)
"""2026-12-27の4,000対局で判定したモデル（lisbun/lisjong#421）。"""
NOT_PROVIDED_CELLS = frozenset({("open3", "13-")})
"""放銃率と期待失点が基準に届かなかった区分（層、巡目）。"""
NO_BREAKDOWN_CELLS = NOT_PROVIDED_CELLS | {
    ("open1", "01-06"),
    ("open2", "07-12"),
    ("open2", "13-"),
    ("open3", "01-06"),
    ("open3", "07-12"),
}
"""待ち形別・点数帯別の内訳が基準に届かなかった区分。"""


class Predictor(Protocol):
    """`network.DealInModel`。PyTorchをここで読み込まないための型。"""

    identity: str

    def predict(
        self, policy_input: PolicyInput, opponent: Seat, activity: Activity
    ) -> DealInPrediction: ...


def provided_deal_in(
    model: Predictor,
    policy_input: PolicyInput,
    opponent: Seat,
    activity: Activity,
    candidates: Iterable[DealInCandidate],
    *,
    decision_id: str,
) -> OpponentDealIn:
    """相手1人への放銃率。基準に届かない区分は未提供、記録の欠落は判定不能にする。"""
    if model.identity != ADOPTED_MODEL:
        raise ValueError("the model has not passed the judgement")
    cell = (
        LAYERS[layer_index(policy_input, opponent)],
        TURN_BANDS[turn_band_index(policy_input)],
    )
    if activity.gaps or activity.ambiguous:
        prediction = PredictionUnavailable(
            DealInStatus.UNDETERMINED, "相手の行動の記録に欠落がある"
        )
    elif cell in NOT_PROVIDED_CELLS:
        prediction = PredictionUnavailable(
            DealInStatus.NOT_PROVIDED, "この副露数と巡目は、精度が基準に届いていない"
        )
    else:
        prediction = model.predict(policy_input, opponent, activity)
    result = estimate_opponent_deal_in(
        policy_input,
        opponent,
        activity,
        candidates,
        prediction,
        decision_id=decision_id,
    )
    # 配牌のままの相手は全て0なので、区分によらず内訳も0と言える。
    breakdown = result.status is DealInStatus.PROVIDED and (
        result.model_identity is None or cell not in NO_BREAKDOWN_CELLS
    )
    return replace(result, breakdown_provided=breakdown)


__all__ = [
    "ADOPTED_MODEL",
    "NOT_PROVIDED_CELLS",
    "NO_BREAKDOWN_CELLS",
    "Predictor",
    "provided_deal_in",
]
