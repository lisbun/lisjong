"""放銃率モデルの採点と合否の判定。PyTorchが必要。

採点の対象は、規則を適用した後の放銃率と、判断者が実際に切れて確実な0でない牌だけ。
15区分（層×巡目）×対局ごとの合計を先に作り、選択・合否・再抽出はその合計だけで行う。
"""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from lisjong.deal_in.estimate import BAND_COUNT, DEAL_IN_TILES, DealInShape
from lisjong.deal_in.features import LAYERS, TILE_CLASSES, TILE_TYPES, TURN_BANDS
from lisjong.deal_in.network import DealInNetwork
from lisjong.deal_in.training import RowSet, column

CELLS = tuple(f"{layer}/{band}" for layer in LAYERS for band in TURN_BANDS)
GROUPS = 5
_CHUNK = 16_384
_EPSILON = 1e-7
_PRIOR_ROWS = 100.0
_TYPE_OF_ROW = torch.tensor(
    [TILE_TYPES.index(tile.tile_type) for tile in DEAL_IN_TILES]
)
_IS_RED = torch.tensor([tile.is_red for tile in DEAL_IN_TILES])

MINIMUM_COUNT = 100
RATIO = (0.90, 1.10)
INTERVAL = (0.80, 1.25)


def _cells(rows: Tensor) -> Tensor:
    return (
        column(rows, "layer").long() * len(TURN_BANDS)
        + column(rows, "turn_band").long()
    )


def iterate_rows(rows: RowSet) -> Iterator[tuple[Tensor, Tensor]]:
    """(行番号, 行)を一定の大きさずつ返す。"""
    for start in range(0, len(rows), _CHUNK):
        index = torch.arange(start, min(start + _CHUNK, len(rows)))
        yield index, rows.rows[index]


def _hits(rows: Tensor) -> Tensor:
    label = column(rows, "label")
    return (label >= 1) & (label <= len(DealInShape))


def _log_loss(probability: Tensor, actual: Tensor) -> Tensor:
    p = probability.clamp(_EPSILON, 1 - _EPSILON)
    return -torch.where(actual, p.log(), (-p).log1p())


@dataclass(frozen=True, slots=True)
class RateTable:
    """比較対象(a)。`deal_in`は区分×牌の分類、`tenpai`は区分、`points`は層×子親。"""

    deal_in: Tensor
    tenpai: Tensor
    points: Tensor

    @classmethod
    def from_rows(cls, rows: RowSet) -> "RateTable":
        size = len(CELLS) * len(TILE_CLASSES)
        tiles = torch.zeros(size, dtype=torch.float64)
        hits = torch.zeros(size, dtype=torch.float64)
        count = torch.zeros(len(CELLS), dtype=torch.float64)
        tenpai = torch.zeros(len(CELLS), dtype=torch.float64)
        for _, batch in iterate_rows(rows):
            cell = _cells(batch)
            count += torch.bincount(cell, minlength=len(CELLS))
            tenpai += torch.bincount(
                cell, column(batch, "tenpai").double(), minlength=len(CELLS)
            )
            used = column(batch, "discardable").bool()
            key = cell.unsqueeze(1) * len(TILE_CLASSES) + column(batch, "tile_class")
            tiles += torch.bincount(key[used], minlength=size)
            hits += torch.bincount(key[used & _hits(batch)], minlength=size)
        tiles, hits = (t.view(len(CELLS), -1) for t in (tiles, hits))
        mean = hits.sum(1, keepdim=True) / tiles.sum(1, keepdim=True).clamp(min=1)
        total = torch.zeros(len(LAYERS) * 2, dtype=torch.float64)
        number = torch.zeros(len(LAYERS) * 2, dtype=torch.float64)
        layer, dealer = (
            column(rows.rows, name)[rows.ron_row].long() for name in ("layer", "dealer")
        )
        key = layer * 2 + dealer
        points = rows.ron_values[:, 2 + BAND_COUNT :].double().sum(1)
        total.index_add_(0, key, points)
        number.index_add_(0, key, torch.ones_like(points))
        return cls(
            deal_in=(hits + _PRIOR_ROWS * mean) / (tiles + _PRIOR_ROWS),
            tenpai=tenpai / count.clamp(min=1),
            points=(total / number.clamp(min=1)).view(len(LAYERS), 2),
        )


def _probabilities(
    network: DealInNetwork, batch: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """(網の中間値, 聴牌確率, 聴牌確率×待ち形の確率)。立直者の聴牌確率は1。"""
    hidden = network.embed(column(batch, "features"))
    tenpai = network.tenpai_logits(hidden).double().sigmoid()
    tenpai = torch.where(column(batch, "layer") == 0, 1.0, tenpai)
    log = network.shape_log_probabilities(hidden, column(batch, "possible"))
    shapes = log.double().exp()[..., 1:] * tenpai.view(-1, 1, 1)
    return hidden, tenpai, shapes


@torch.no_grad()
def cell_log_losses(rows: RowSet, predict) -> Tensor:
    """区分ごとの、放銃率の対数損失の平均。`predict`は行から(行, 34)の確率を返す。"""
    total = torch.zeros(len(CELLS), dtype=torch.float64)
    count = torch.zeros(len(CELLS), dtype=torch.float64)
    for _, batch in iterate_rows(rows):
        used = column(batch, "discardable").bool()
        loss = _log_loss(predict(batch), _hits(batch)) * used
        cell = _cells(batch)
        total.index_add_(0, cell, loss.sum(1))
        count.index_add_(0, cell, used.sum(1).double())
    if (count == 0).any():
        raise ValueError("a cell has no discardable tile")
    return total / count


def table_deal_in(table: RateTable, batch: Tensor) -> Tensor:
    return table.deal_in[_cells(batch).unsqueeze(1), column(batch, "tile_class").long()]


def network_deal_in(network: DealInNetwork, batch: Tensor) -> Tensor:
    return _probabilities(network, batch)[2].sum(-1)


def selection_score(network: DealInNetwork, rows: RowSet, base: Tensor) -> float:
    """区分ごとの損失を比較対象(a)で割り、15区分で平均した値。小さいほど良い。"""
    losses = cell_log_losses(rows, lambda batch: network_deal_in(network, batch))
    return float((losses / base).mean())


@torch.no_grad()
def _by_cell(network: DealInNetwork, rows: RowSet) -> list[tuple[Tensor, Tensor]]:
    """区分ごとの、切れる牌すべての(予測, 実際にロン可能か)。"""
    parts: list[list[tuple[Tensor, Tensor]]] = [[] for _ in CELLS]
    for _, batch in iterate_rows(rows):
        used = column(batch, "discardable").bool()
        cell = _cells(batch).unsqueeze(1).expand_as(used)[used]
        probability, hit = network_deal_in(network, batch)[used], _hits(batch)[used]
        for index in cell.unique().tolist():
            chosen = cell == index
            parts[index].append((probability[chosen], hit[chosen]))
    empty = (torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.bool))
    return [
        tuple(torch.cat(values) for values in zip(*(part or [empty]), strict=True))
        for part in parts
    ]


def rank_quality(network: DealInNetwork, rows: RowSet) -> list[float | None]:
    """区分ごとの順位の指標（AUC）。ロンできる牌の予測が、できない牌より高い割合。"""
    result: list[float | None] = []
    for probability, hit in _by_cell(network, rows):
        high, low = probability[hit], probability[~hit].sort().values
        if not len(high) or not len(low):
            result.append(None)
            continue
        below = torch.searchsorted(low, high) + torch.searchsorted(
            low, high, right=True
        )
        result.append(float(below.double().mean() / 2 / len(low)))
    return result


def group_edges(
    network: DealInNetwork, rows: RowSet, *, scale: float, minimum: float = 150.0
) -> list[list[float]]:
    """区分ごとに、予測の合計が等しい組の境界（組数−1個）を決める。

    `scale`は、採点する対局数÷この対局数。1組の見込み件数が`minimum`に届くまで
    組数を減らす。
    """
    edges = []
    for probability, _ in _by_cell(network, rows):
        ordered = probability.sort().values
        cumulative = ordered.cumsum(0)
        total = float(cumulative[-1]) if len(ordered) else 0.0
        groups = max(1, min(GROUPS, math.floor(total * scale / minimum)))
        targets = torch.arange(1, groups, dtype=torch.float64) * total / groups
        edges.append(ordered[torch.searchsorted(cumulative, targets)].tolist())
    return edges


_WIDTHS = (
    ("tiles", 1),
    ("hits", 1),
    ("predicted", 1),
    ("loss", 1),
    ("base_loss", 1),
    ("rounds", 1),
    ("rows", 1),
    ("tenpai_hits", 1),
    ("tenpai_predicted", 1),
    ("tenpai_loss", 1),
    ("tenpai_base_loss", 1),
    ("group_hits", GROUPS),
    ("group_predicted", GROUPS),
    ("shape_hits", len(DealInShape)),
    ("shape_predicted", len(DealInShape)),
    ("band_hits", BAND_COUNT),
    ("band_predicted", BAND_COUNT),
    ("points_error", 1),
    ("base_points_error", 1),
    ("all_tiles_hits", 1),
    ("all_tiles_predicted", 1),
    ("red_hits", 1),
    ("red_predicted", 1),
    ("red_points", 1),
    ("red_points_predicted", 1),
)
STATISTICS: dict[str, slice] = {}
for _name, _width in _WIDTHS:
    _start = max((s.stop for s in STATISTICS.values()), default=0)
    STATISTICS[_name] = slice(_start, _start + _width)
_STATISTIC_COUNT = sum(width for _, width in _WIDTHS)


@torch.no_grad()
def statistics(
    network: DealInNetwork,
    band_means: Sequence[Sequence[float]],
    table: RateTable,
    edges: Sequence[Sequence[float]],
    rows: RowSet,
) -> Tensor:
    """(対局, 区分, 項目)の合計。項目の位置は`STATISTICS`。"""
    means = torch.tensor(band_means, dtype=torch.float64)
    padded = torch.full((len(CELLS), GROUPS - 1), math.inf, dtype=torch.float64)
    for cell, values in enumerate(edges):
        padded[cell, : len(values)] = torch.tensor(values, dtype=torch.float64)
    total = torch.zeros(
        rows.game_count * len(CELLS), _STATISTIC_COUNT, dtype=torch.float64
    )
    round_keys = []
    for index, batch in iterate_rows(rows):
        count = len(index)
        part = torch.zeros(count, _STATISTIC_COUNT, dtype=torch.float64)

        def put(name: str, value: Tensor) -> None:
            part[:, STATISTICS[name]] = value.double().view(count, -1)

        cell = _cells(batch)
        key = rows.game[index] * len(CELLS) + cell
        hidden, tenpai, shapes = _probabilities(network, batch)
        deal_in = shapes.sum(-1)
        used = column(batch, "discardable").bool()
        hit = _hits(batch)
        base = table_deal_in(table, batch)
        put("tiles", used.sum(1))
        put("hits", (used & hit).sum(1))
        put("predicted", (deal_in * used).sum(1))
        put("loss", (_log_loss(deal_in, hit) * used).sum(1))
        put("base_loss", (_log_loss(base, hit) * used).sum(1))
        valid = column(batch, "label") != 255
        put("all_tiles_hits", (valid & hit).sum(1))
        put("all_tiles_predicted", (deal_in * valid).sum(1))

        other = column(batch, "layer") != 0
        waiting = column(batch, "tenpai") == 1
        put("rows", other)
        put("tenpai_hits", waiting & other)
        put("tenpai_predicted", tenpai * other)
        put("tenpai_loss", _log_loss(tenpai, waiting) * other)
        put("tenpai_base_loss", _log_loss(table.tenpai[cell], waiting) * other)

        group = (deal_in.unsqueeze(-1) > padded[cell].unsqueeze(1)).sum(-1)
        one_hot = torch.nn.functional.one_hot(group, GROUPS) * used.unsqueeze(-1)
        put("group_hits", (one_hot * hit.unsqueeze(-1)).sum(1))
        put("group_predicted", (one_hot * deal_in.unsqueeze(-1)).sum(1))
        label = column(batch, "label").unsqueeze(-1)
        numbers = torch.arange(1, len(DealInShape) + 1)
        put("shape_hits", ((label == numbers) & used.unsqueeze(-1)).sum(1))
        put("shape_predicted", (shapes * used.unsqueeze(-1)).sum(1))

        # 赤5と通常5を分けた37行での、点数帯と期待失点。
        used37 = column(batch, "discardable37").bool()
        bands = torch.einsum(
            "rts,rtsb->rtb",
            shapes[:, _TYPE_OF_ROW],
            network.band_logits(hidden).double().softmax(-1),
        )
        put("band_predicted", (bands * used37.unsqueeze(-1)).sum(1))
        position, rons = rows.rons_of(index)
        tile = rons[:, 0].long()
        counted = used37[position, tile]
        actual_bands = torch.zeros(count, BAND_COUNT, dtype=torch.float64)
        actual_bands.index_add_(
            0, position[counted], rons[counted, 2 : 2 + BAND_COUNT].double()
        )
        put("band_hits", actual_bands)
        actual = torch.zeros(count, len(DEAL_IN_TILES), dtype=torch.float64)
        actual[position, tile] = rons[:, 2 + BAND_COUNT :].double().sum(1)
        dealer = column(batch, "dealer").long()
        points = torch.einsum("rtb,rb->rt", bands, means[dealer])
        plain = deal_in[:, _TYPE_OF_ROW] * table.points[
            column(batch, "layer").long(), dealer
        ].unsqueeze(1)
        red = used37 & _IS_RED
        hit37 = torch.zeros(count, len(DEAL_IN_TILES), dtype=torch.bool)
        hit37[position, tile] = True
        put("red_hits", (red & hit37).sum(1))
        put("red_predicted", (deal_in[:, _TYPE_OF_ROW] * red).sum(1))
        put("red_points", (actual * red).sum(1))
        put("red_points_predicted", (points * red).sum(1))
        put("points_error", ((points - actual) ** 2 * used37).sum(1))
        put("base_points_error", ((plain - actual) ** 2 * used37).sum(1))
        total.index_add_(0, key, part)

        marked = (used & hit).any(1)
        seat = column(batch, "round").long() * 4 + column(batch, "opponent").long()
        round_keys.append((key[marked] * 1024 + seat[marked]).unique())
    unique = torch.cat(round_keys).unique() // 1024
    total[:, STATISTICS["rounds"]] = (
        torch.bincount(unique, minlength=len(total)).double().unsqueeze(1)
    )
    if not torch.isfinite(total).all():
        raise FloatingPointError("a statistic is not finite")
    return total.view(rows.game_count, len(CELLS), _STATISTIC_COUNT)


def _ratio(predicted: float, hits: float) -> float:
    return predicted / hits if hits > 0 else math.inf


def _inside(value: float, limits: tuple[float, float]) -> bool:
    return limits[0] <= value <= limits[1]


def judge(
    stats: Tensor,
    edges: Sequence[Sequence[float]],
    *,
    samples: int = 1_000,
    seed: int = 421_100,
) -> dict[str, dict[str, object]]:
    """15区分の合否と内訳。再抽出は対局を単位にする。"""
    games = stats.shape[0]
    generator = torch.Generator().manual_seed(seed)
    draws = torch.stack(
        [
            torch.bincount(
                torch.randint(games, (games,), generator=generator), minlength=games
            )
            for _ in range(samples)
        ]
    ).double()
    resampled = (draws @ stats.reshape(games, -1)).view(samples, *stats.shape[1:])
    observed = stats.sum(0)

    def interval(values: Tensor) -> list[float]:
        # 実際の件数が0の標本は無限大とし、区間の外へ出す。
        values = values.nan_to_num(nan=math.inf, posinf=math.inf).sort().values
        low = values[math.floor(0.025 * (samples - 1))]
        high = values[math.ceil(0.975 * (samples - 1))]
        return [float(low), float(high)]

    result = {}
    for cell, name in enumerate(CELLS):

        def value(key: str) -> float:
            return float(observed[cell, STATISTICS[key]])

        def values(key: str) -> list[float]:
            return observed[cell, STATISTICS[key]].tolist()

        def sampled(key: str) -> Tensor:
            return resampled[:, cell, STATISTICS[key]].squeeze(-1)

        def compare(prefix: str) -> dict[str, object]:
            loss, base = value(f"{prefix}loss"), value(f"{prefix}base_loss")
            difference = interval(
                sampled(f"{prefix}loss") - sampled(f"{prefix}base_loss")
            )
            predicted, hits = f"{prefix}predicted", f"{prefix}hits"
            ratio = _ratio(value(predicted), value(hits))
            ratio_interval = interval(sampled(predicted) / sampled(hits))
            count = value("rows" if prefix else "tiles")
            return {
                "loss": loss / max(count, 1),
                "base_loss": base / max(count, 1),
                "difference_interval": [d / max(count, 1) for d in difference],
                "better": loss < base and difference[1] < 0,
                "ratio": ratio,
                "ratio_interval": ratio_interval,
                "calibrated": _inside(ratio, RATIO)
                and all(_inside(end, INTERVAL) for end in ratio_interval),
            }

        groups = [
            _ratio(p, h)
            for p, h in zip(
                values("group_predicted"), values("group_hits"), strict=True
            )
        ][: len(edges[cell]) + 1]
        deal_in = compare("")
        checks = {
            "count": value("rounds") >= MINIMUM_COUNT,
            "deal_in_loss": deal_in["better"],
            "deal_in_ratio": deal_in["calibrated"],
            "groups": all(_inside(ratio, INTERVAL) for ratio in groups),
        }
        entry: dict[str, object] = {
            "rounds": value("rounds"),
            "tiles": value("tiles"),
            "hits": value("hits"),
            "deal_in": deal_in,
            "group_ratios": groups,
        }
        if not name.startswith("riichi/"):
            entry["tenpai"] = tenpai = compare("tenpai_")
            checks["tenpai"] = tenpai["better"] and tenpai["calibrated"]
        provided = all(checks.values())
        breakdown = {}
        for kind in ("shape", "band"):
            breakdown[kind] = [
                {
                    "hits": h,
                    "ratio": _ratio(p, h),
                    "status": "unconfirmed"
                    if h < MINIMUM_COUNT
                    else "ok"
                    if _inside(_ratio(p, h), INTERVAL)
                    else "failed",
                }
                for p, h in zip(
                    values(f"{kind}_predicted"), values(f"{kind}_hits"), strict=True
                )
            ]
        entry["checks"] = checks
        entry["provided"] = provided
        entry["breakdown"] = breakdown
        entry["breakdown_provided"] = provided and all(
            row["status"] != "failed" for rows in breakdown.values() for row in rows
        )
        entry["points_provided"] = provided and value("points_error") < value(
            "base_points_error"
        )
        # ここから下は参考で、合否に使わない。
        entry["all_tiles_ratio"] = _ratio(
            value("all_tiles_predicted"), value("all_tiles_hits")
        )
        entry["red_fives"] = {
            "hits": value("red_hits"),
            "ratio": _ratio(value("red_predicted"), value("red_hits")),
            "points_ratio": _ratio(value("red_points_predicted"), value("red_points")),
        }
        result[name] = entry
    return result


__all__ = [
    "CELLS",
    "GROUPS",
    "STATISTICS",
    "RateTable",
    "cell_log_losses",
    "group_edges",
    "iterate_rows",
    "judge",
    "network_deal_in",
    "rank_quality",
    "selection_score",
    "statistics",
    "table_deal_in",
]
