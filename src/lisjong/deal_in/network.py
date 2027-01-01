"""放銃率の予測モデルと保存形式。PyTorch（`ml` extra）が必要。

公開情報だけから、聴牌確率・牌種別の待ち形・牌と待ち形別の点数帯を1つの全結合網で出す。
隠れ層なし（`hidden=()`）は比較用の線形モデルになる。正解を扱うmoduleは読み込まない。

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
    FEATURE_SCALES,
    TILE_TYPES,
    encode,
    shape_masks,
)
from lisjong.deal_in.rules import DealInPrediction, certain_ron_illegal_tile_types
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.seat import Seat

MODEL_SCHEMA = "deal-in-model-v1"
SHAPE_COUNT = len(DealInShape)
_TILES = len(TILE_TYPES)
_ROWS = len(DEAL_IN_TILES)
_SHAPE_OUTPUTS = _TILES * (SHAPE_COUNT + 1)
_BAND_OUTPUTS = _ROWS * SHAPE_COUNT * BAND_COUNT


class DealInNetwork(nn.Module):
    """入力は`features.encode`のbyte列（uint8）。出力はすべて対数オッズ。"""

    def __init__(self, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = []
        width = FEATURE_COUNT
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

    def embed(self, features: Tensor) -> Tensor:
        return self.body(features.float() * self.scale)

    def tenpai_logits(self, hidden: Tensor) -> Tensor:
        return self.tenpai(hidden).squeeze(-1)

    def shape_log_probabilities(self, hidden: Tensor, possible: Tensor) -> Tensor:
        """(行, 34, 6)。成立しない待ち形を除いてから合計を1にする。"""
        logits = self.shapes(hidden).view(-1, _TILES, SHAPE_COUNT + 1)
        bits = torch.arange(SHAPE_COUNT)
        allowed = (possible.unsqueeze(-1).int() >> bits) & 1 == 1
        allowed = torch.cat([torch.ones_like(allowed[..., :1]), allowed], dim=-1)
        return logits.masked_fill(~allowed, -torch.inf).log_softmax(-1)

    def band_logits(self, hidden: Tensor) -> Tensor:
        """(行, 37, 待ち形5, 点数帯7)。"""
        return self.bands(hidden).view(-1, _ROWS, SHAPE_COUNT, BAND_COUNT)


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
        possible = shape_masks(policy_input, opponent)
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


def _weights_bytes(network: DealInNetwork) -> bytes:
    values = array.array("f")
    for parameter in network.parameters():
        values.extend(parameter.detach().flatten().tolist())
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


def _manifest(hidden, band_means, weights: bytes) -> dict[str, object]:
    return {
        "schema": MODEL_SCHEMA,
        "definition": DEAL_IN_DEFINITION,
        "features": FEATURE_DEFINITION,
        "feature_count": FEATURE_COUNT,
        "hidden": list(hidden),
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
    manifest = _manifest(network.hidden, band_means, weights)
    path.mkdir()
    (path / "weights.f32").write_bytes(weights)
    (path / "manifest.json").write_text(_text(manifest), encoding="utf-8", newline="\n")
    return load_model(path)


def load_model(path: Path) -> DealInModel:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    weights = (path / "weights.f32").read_bytes()
    try:
        hidden = tuple(manifest["hidden"])
        means = tuple(tuple(row) for row in manifest["band_means"])
    except (KeyError, TypeError) as error:
        raise ValueError("the model manifest is malformed") from error
    if any(type(size) is not int or size <= 0 for size in hidden):
        raise ValueError("hidden sizes must be positive integers")
    if manifest != _manifest(hidden, means, weights):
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
    if flat.numel() != sum(p.numel() for p in network.parameters()):
        raise ValueError("the weights do not match the model size")
    if not torch.isfinite(flat).all():
        raise ValueError("the weights must be finite")
    offset = 0
    with torch.no_grad():
        for parameter in network.parameters():
            size = parameter.numel()
            parameter.copy_(flat[offset : offset + size].view_as(parameter))
            offset += size
    network.eval()
    return DealInModel(network, means, _identity(manifest))


__all__ = [
    "MODEL_SCHEMA",
    "SHAPE_COUNT",
    "DealInModel",
    "DealInNetwork",
    "load_model",
    "save_model",
]
