"""放銃率の予測モデルと保存形式。PyTorch（`ml` extra）が必要。

公開情報だけから、聴牌確率・牌種別の待ち形・牌と待ち形別の点数帯を1つの網で出す。
採用しているのは隠れ層なし（`hidden=()`）の線形モデル。区分（層×巡目）を入力から求めて
加え、出力の高さと広がりを区分ごとに補正する。正解を扱うmoduleは読み込まない。

保存形式は`manifest.json`と`weights.f32`（little-endian float32）だけで、callableや
pickleを保存・復元しない。版・大きさ・hashが違えば読み込みを拒否する。
"""

import array
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from lisjong.belief.opponent_activity import Activity
from lisjong.deal_in.estimate import (
    BAND_COUNT,
    DEAL_IN_DEFINITION,
    DEAL_IN_TILES,
    DealInShape,
    band_lower_bounds,
)
from lisjong.deal_in.features import (
    FEATURE_COUNT,
    FEATURE_DEFINITION,
    FEATURE_NAMES,
    FEATURE_SCALES,
    LAYERS,
    TILE_TYPES,
    TURN_BANDS,
    encode,
    shape_masks,
)
from lisjong.deal_in.rules import DealInPrediction, certain_ron_illegal_tile_types
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.seat import Seat

MODEL_SCHEMA = "deal-in-model-v3"
CELL_COUNT = len(LAYERS) * len(TURN_BANDS)
"""区分の数。番号は「層の番号×3＋巡目の番号」。"""
SHAPE_COUNT = len(DealInShape)
_TILES = len(TILE_TYPES)
_ROWS = len(DEAL_IN_TILES)
_SHAPE_OUTPUTS = _TILES * (SHAPE_COUNT + 1)
_BAND_OUTPUTS = _ROWS * SHAPE_COUNT * BAND_COUNT
_RIICHI, _OPEN_MELDS, _TURN = (
    FEATURE_NAMES.index(name) for name in ("target_riichi", "target_open_melds", "turn")
)


def feature_cells(features: Tensor) -> Tensor:
    """入力の行から区分の番号を求める。`layer_index`・`turn_band_index`と同じ分け方。"""
    melds = features[:, _OPEN_MELDS].long()
    layer = torch.where(melds == 0, 4, melds.clamp(max=3))
    layer = torch.where(features[:, _RIICHI] > 0, 0, layer)
    turn = features[:, _TURN].long()
    return layer * len(TURN_BANDS) + (turn > 6).long() + (turn > 12).long()


def log_wait_total(log: Tensor) -> Tensor:
    """待ち形の対数確率(行, 34, 6)から、聴牌時にロンできる牌の数の見込みの対数。

    牌ごとの予測は互いを見ないので、手がかりが重なると合計が実際の待ちの数を超える。
    成立する待ち形のない牌（確実にロンされない牌を含む）は0として数える。
    """
    return (1.0 - log[..., 0].exp()).sum(-1).clamp(min=0.05).log()


def shift_shapes(log: Tensor, values: Tensor, total: Tensor) -> Tensor:
    """待ち形の対数確率(…, 6)を補正する。合計は1、成立しない待ち形は0のまま。

    `values`は待ち形1〜5の加算値、全体に掛ける値、`total`（`log_wait_total`）の1次と
    2次の係数。
    """
    possible = log.isfinite()
    scale, first, second = values[..., SHAPE_COUNT:].split(1, dim=-1)
    total = total.unsqueeze(-1)
    scaled = log.masked_fill(~possible, 0.0) * scale
    moved = scaled[..., 1:] + values[..., :SHAPE_COUNT]
    moved = moved + first * total + second * total**2
    scaled = torch.cat([scaled[..., :1], moved], dim=-1)
    return scaled.masked_fill(~possible, -torch.inf).log_softmax(-1)


class DealInNetwork(nn.Module):
    """入力は`features.encode`のbyte列（uint8）。

    `embed`の出力の末尾`CELL_COUNT`個は区分のone-hotで、補正の選択に使う。
    """

    def __init__(self, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = []
        width = FEATURE_COUNT + CELL_COUNT
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size
        self.body = nn.Sequential(*layers)
        self.tenpai = nn.Linear(width, 1)
        self.shapes = nn.Linear(width, _SHAPE_OUTPUTS)
        self.bands = nn.Linear(width, _BAND_OUTPUTS)
        self.register_buffer(
            "scale", 1.0 / torch.tensor(FEATURE_SCALES), persistent=False
        )
        # 区分ごとの補正。聴牌は(加算, 倍率)、待ち形は(加算×5, 倍率,
        # 待ちの数の見込みの係数×2)、点数帯は加算×7。
        self.calibrated = False
        self.register_buffer(
            "tenpai_calibration", torch.tensor([[0.0, 1.0]] * CELL_COUNT)
        )
        self.register_buffer(
            "shape_calibration",
            torch.tensor([[0.0] * SHAPE_COUNT + [1.0, 0.0, 0.0]] * CELL_COUNT),
        )
        self.register_buffer("band_calibration", torch.zeros(CELL_COUNT, BAND_COUNT))

    def embed(self, features: Tensor) -> Tensor:
        cells = nn.functional.one_hot(feature_cells(features), CELL_COUNT).float()
        values = torch.cat([features.float() * self.scale, cells], dim=1)
        return torch.cat([self.body(values), cells], dim=1)

    @staticmethod
    def cells(hidden: Tensor) -> Tensor:
        return hidden[:, -CELL_COUNT:].argmax(1)

    def tenpai_logits(self, hidden: Tensor) -> Tensor:
        logits = self.tenpai(hidden[:, :-CELL_COUNT]).squeeze(-1)
        if not self.calibrated:
            return logits
        values = self.tenpai_calibration[self.cells(hidden)].double()
        return logits.double() * values[:, 1] + values[:, 0]

    def shape_log_probabilities(self, hidden: Tensor, possible: Tensor) -> Tensor:
        """(行, 34, 6)。成立しない待ち形を除いてから合計を1にする。"""
        logits = self.shapes(hidden[:, :-CELL_COUNT]).view(-1, _TILES, SHAPE_COUNT + 1)
        bits = torch.arange(SHAPE_COUNT)
        allowed = (possible.unsqueeze(-1).int() >> bits) & 1 == 1
        allowed = torch.cat([torch.ones_like(allowed[..., :1]), allowed], dim=-1)
        log = logits.masked_fill(~allowed, -torch.inf).log_softmax(-1)
        if not self.calibrated:
            return log
        values = self.shape_calibration[self.cells(hidden)].double()
        log = log.double()
        return shift_shapes(log, values.unsqueeze(1), log_wait_total(log).unsqueeze(1))

    def band_logits(self, hidden: Tensor) -> Tensor:
        """(行, 37, 待ち形5, 点数帯7)。"""
        logits = self.bands(hidden[:, :-CELL_COUNT])
        logits = logits.view(-1, _ROWS, SHAPE_COUNT, BAND_COUNT)
        if not self.calibrated:
            return logits
        values = self.band_calibration[self.cells(hidden)].double()
        return logits.double() + values.view(-1, 1, 1, BAND_COUNT)


@dataclass(frozen=True, slots=True)
class DealInModel:
    """学習済みの網と、点数帯ごとの平均点（子、親の順）。"""

    network: DealInNetwork
    band_means: tuple[tuple[float, ...], tuple[float, ...]]
    identity: str

    def predict(
        self, policy_input: PolicyInput, opponent: Seat, activity: Activity
    ) -> DealInPrediction:
        """`rules.estimate_opponent_deal_in`へ渡す予測を作る。"""
        zeros = certain_ron_illegal_tile_types(
            policy_input, opponent, history_complete=activity.gaps == 0
        )
        features = encode(policy_input, opponent, activity, zeros)
        possible = shape_masks(policy_input, opponent, zeros)
        with torch.no_grad():
            hidden = self.network.embed(torch.tensor([list(features)]).byte())
            tenpai = self.network.tenpai_logits(hidden).double().sigmoid()
            shapes = self.network.shape_log_probabilities(
                hidden, torch.tensor([list(possible)])
            )
            bands = self.network.band_logits(hidden).double().softmax(-1)
            shapes = shapes.double().exp()
        dealer = opponent == policy_input.round.dealer_seat
        return DealInPrediction(
            model_identity=self.identity,
            tenpai=tenpai.item(),
            shapes=tuple(map(tuple, shapes[0].tolist())),
            bands=tuple(tuple(map(tuple, row)) for row in bands[0].tolist()),
            band_mean_points=self.band_means[dealer],
        )


def _stored(network: DealInNetwork) -> list[Tensor]:
    return [
        *network.parameters(),
        network.tenpai_calibration,
        network.shape_calibration,
        network.band_calibration,
    ]


def _weights_bytes(network: DealInNetwork) -> bytes:
    values = array.array("f")
    for stored in _stored(network):
        values.extend(stored.detach().flatten().tolist())
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


def _manifest(hidden, calibrated, band_means, weights: bytes) -> dict[str, object]:
    return {
        "schema": MODEL_SCHEMA,
        "definition": DEAL_IN_DEFINITION,
        "features": FEATURE_DEFINITION,
        "feature_count": FEATURE_COUNT,
        "hidden": list(hidden),
        "calibrated": calibrated,
        "band_means": [list(row) for row in band_means],
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
    }


def _text(manifest: dict[str, object]) -> str:
    return json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _identity(manifest: dict[str, object]) -> str:
    return "deal-in:" + hashlib.sha256(_text(manifest).encode()).hexdigest()


def save_model(path: Path, network: DealInNetwork, band_means) -> DealInModel:
    """新しいfolderへ保存する。既存のfolderは上書きしない。"""
    weights = _weights_bytes(network)
    manifest = _manifest(network.hidden, network.calibrated, band_means, weights)
    path.mkdir()
    (path / "weights.f32").write_bytes(weights)
    (path / "manifest.json").write_text(_text(manifest), encoding="utf-8", newline="\n")
    return load_model(path)


def load_model(path: Path) -> DealInModel:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    weights = (path / "weights.f32").read_bytes()
    try:
        hidden = tuple(manifest["hidden"])
        calibrated = manifest["calibrated"]
        means = tuple(tuple(row) for row in manifest["band_means"])
    except (KeyError, TypeError) as error:
        raise ValueError("the model manifest is malformed") from error
    if any(type(size) is not int or size <= 0 for size in hidden):
        raise ValueError("hidden sizes must be positive integers")
    if type(calibrated) is not bool:
        raise ValueError("calibrated must be a bool")
    if manifest != _manifest(hidden, calibrated, means, weights):
        raise ValueError("the model does not match this definition or its hash")
    if len(means) != 2:
        raise ValueError("band means must have child and dealer rows")
    for dealer, row in enumerate(means):
        bounds = (*band_lower_bounds(bool(dealer)), float("inf"))
        if len(row) != BAND_COUNT or any(
            not low <= mean < high
            for mean, low, high in zip(row, bounds[:-1], bounds[1:], strict=True)
        ):
            raise ValueError("band means must lie inside each point band")
    values = array.array("f")
    values.frombytes(weights)
    if sys.byteorder == "big":
        values.byteswap()
    flat = torch.tensor(values, dtype=torch.float32)
    network = DealInNetwork(hidden)
    if flat.numel() != sum(stored.numel() for stored in _stored(network)):
        raise ValueError("the weights do not match the model size")
    if not torch.isfinite(flat).all():
        raise ValueError("the weights must be finite")
    offset = 0
    with torch.no_grad():
        for stored in _stored(network):
            size = stored.numel()
            stored.copy_(flat[offset : offset + size].view_as(stored))
            offset += size
    network.calibrated = calibrated
    network.eval()
    return DealInModel(network, means, _identity(manifest))


__all__ = [
    "CELL_COUNT",
    "MODEL_SCHEMA",
    "SHAPE_COUNT",
    "DealInModel",
    "DealInNetwork",
    "feature_cells",
    "load_model",
    "log_wait_total",
    "save_model",
    "shift_shapes",
]
