"""`examples`の行の保存・読み込みと、`network`の学習。PyTorchが必要。

行の集まりは、`rows.u8`（固定長の行）・`rons.bin`（ロンできる牌）・`index.json`
（対局ごとの行数とhash）の3つのfile。対局の順を保つので、先頭のK対局だけを使える。
"""

import copy
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from lisjong.deal_in.estimate import BAND_COUNT, band_lower_bounds
from lisjong.deal_in.examples import (
    EXCLUDED,
    RON_FIELDS,
    RON_ROW,
    ROW_COLUMNS,
    ROW_DEFINITION,
    ROW_WIDTH,
    GameRows,
)
from lisjong.deal_in.features import FEATURE_DEFINITION
from lisjong.deal_in.network import DealInNetwork


def write_rows(
    path: Path, games: Iterable[tuple[str, GameRows]], info: dict[str, object]
) -> dict[str, object]:
    """対局を渡された順に書く。既存のfolderは上書きしない。"""
    path.mkdir()
    entries = []
    offset = 0
    row_hash, ron_hash = hashlib.sha256(), hashlib.sha256()
    with (path / "rows.u8").open("xb") as rows, (path / "rons.bin").open("xb") as rons:
        for game_id, game in games:
            moved = b"".join(
                RON_ROW.pack(offset + row, *values)
                for row, *values in RON_ROW.iter_unpack(game.rons)
            )
            rows.write(game.rows)
            rons.write(moved)
            row_hash.update(game.rows)
            ron_hash.update(moved)
            entries.append(
                {
                    "id": game_id,
                    "rows": game.row_count,
                    "rons": len(moved) // RON_ROW.size,
                    "skipped_opening": game.skipped_opening,
                }
            )
            offset += game.row_count
    index = {
        "definition": ROW_DEFINITION,
        "features": FEATURE_DEFINITION,
        "row_width": ROW_WIDTH,
        "rows_sha256": row_hash.hexdigest(),
        "rons_sha256": ron_hash.hexdigest(),
        "info": info,
        "games": entries,
    }
    with (path / "index.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(index, file, indent=1, sort_keys=True)
        file.write("\n")
    return index


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass(frozen=True, slots=True)
class RowSet:
    """先頭から`game_count`対局分の行。`rows`はfileを直接参照し、全体を読み込まない。"""

    rows: Tensor
    game: Tensor
    game_count: int
    ron_row: Tensor
    ron_values: Tensor
    ron_start: Tensor

    def __len__(self) -> int:
        return self.rows.shape[0]

    def first_games(self, count: int) -> "RowSet":
        if not 0 < count <= self.game_count:
            raise ValueError("not enough games")
        rows = int((self.game < count).sum())
        rons = int(self.ron_start[rows])
        return RowSet(
            self.rows[:rows],
            self.game[:rows],
            count,
            self.ron_row[:rons],
            self.ron_values[:rons],
            self.ron_start[: rows + 1],
        )

    def rons_of(self, index: Tensor) -> tuple[Tensor, Tensor]:
        """選んだ行の、ロンできる牌。(選んだ行の中での位置, 値)を返す。"""
        start = self.ron_start[index]
        counts = self.ron_start[index + 1] - start
        position = torch.repeat_interleave(torch.arange(len(index)), counts)
        before = counts.cumsum(0) - counts
        picked = torch.arange(len(position)) - before[position] + start[position]
        return position, self.ron_values[picked]


def column(rows: Tensor, name: str) -> Tensor:
    """行のうち、1つの項目。幅1の項目は1次元で返す。"""
    start, end = ROW_COLUMNS[name]
    return rows[:, start] if end - start == 1 else rows[:, start:end]


def load_rows(path: Path) -> RowSet:
    index = json.loads((path / "index.json").read_text(encoding="utf-8"))
    expected = (ROW_DEFINITION, FEATURE_DEFINITION, ROW_WIDTH)
    if (index["definition"], index["features"], index["row_width"]) != expected:
        raise ValueError("the rows were made with another definition")
    for name, key in (("rows.u8", "rows_sha256"), ("rons.bin", "rons_sha256")):
        if _sha256(path / name) != index[key]:
            raise ValueError(f"{name} does not match its hash")
    games = index["games"]
    row_count = sum(game["rows"] for game in games)
    ron_count = sum(game["rons"] for game in games)
    rows = torch.from_file(
        str(path / "rows.u8"), size=row_count * ROW_WIDTH, dtype=torch.uint8
    ).view(row_count, ROW_WIDTH)
    rons = torch.from_file(
        str(path / "rons.bin"), size=ron_count * RON_ROW.size, dtype=torch.uint8
    ).view(ron_count, RON_ROW.size)
    ron_row = rons[:, :8].contiguous().view(torch.int64).view(-1)
    ron_values = rons[:, 8:].contiguous().view(torch.float32).view(-1, RON_FIELDS)
    counts = torch.bincount(ron_row, minlength=row_count)
    return RowSet(
        rows=rows,
        game=torch.repeat_interleave(
            torch.arange(len(games)), torch.tensor([game["rows"] for game in games])
        ),
        game_count=len(games),
        ron_row=ron_row,
        ron_values=ron_values,
        ron_start=torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]),
    )


def band_mean_points(rows: RowSet) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """ロンできる牌の点数の、子・親別、点数帯ごとの平均。例がない帯は下限を使う。"""
    dealer = column(rows.rows, "dealer")[rows.ron_row].bool()
    result = []
    for is_dealer in (False, True):
        values = rows.ron_values[dealer == is_dealer].double()
        weight = values[:, 2 : 2 + BAND_COUNT].sum(0)
        points = values[:, 2 + BAND_COUNT :].sum(0)
        result.append(
            tuple(
                # float32の丸めで下限をわずかに下回るのを防ぐ。
                max(float(points[band] / weight[band]), float(low))
                if weight[band] > 0
                else float(low)
                for band, low in enumerate(band_lower_bounds(is_dealer))
            )
        )
    return result[0], result[1]


def _loss(network: DealInNetwork, rows: RowSet, index: Tensor) -> Tensor:
    batch = rows.rows[index]
    hidden = network.embed(column(batch, "features"))
    tenpai = column(batch, "tenpai")
    other = column(batch, "layer") != 0
    zero = hidden.sum() * 0.0
    parts = [zero]
    if other.any():
        parts.append(
            torch.nn.functional.binary_cross_entropy_with_logits(
                network.tenpai_logits(hidden)[other], tenpai[other].float()
            )
        )
    waiting = tenpai == 1
    label = column(batch, "label")[waiting]
    used = label != EXCLUDED
    if used.any():
        log = network.shape_log_probabilities(
            hidden[waiting], column(batch, "possible")[waiting]
        )
        parts.append(-log[used].gather(-1, label[used].long().unsqueeze(-1)).mean())
    position, rons = rows.rons_of(index)
    if len(rons):
        tile, shape = rons[:, 0].long(), rons[:, 1].long() - 1
        # 点数帯の出力は大きいので、ロンできる牌のある行だけで計算する。
        owners, place = position.unique_consecutive(return_inverse=True)
        logits = network.band_logits(hidden[owners])
        log = logits[place, tile, shape].log_softmax(-1)
        parts.append(-(log * rons[:, 2 : 2 + BAND_COUNT]).sum(-1).mean())
    return torch.stack(parts).sum()


_AVERAGED_UPDATES = 500


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    hidden: tuple[int, ...]
    seed: int
    updates: int = 14_000
    evaluate_every: int = 1_400
    batch: int = 4_096
    learning_rate: float = 0.001


def train(
    rows: RowSet,
    settings: TrainingSettings,
    evaluate: Callable[[DealInNetwork], float],
    *,
    deadline: float = math.inf,
    log: Callable[[dict[str, object]], None] = lambda _: None,
) -> tuple[DealInNetwork, list[dict[str, object]]]:
    """学習し、`evaluate`が最も小さかった時点の網と経過を返す。

    学習率は余弦の形で下げる。評価して返すのは、直近の重みをならした移動平均の網。
    `deadline`は`time.monotonic()`の時刻。過ぎたら、または値が有限でなければ止める。
    """
    torch.manual_seed(settings.seed)
    order = torch.Generator().manual_seed(settings.seed)
    network = DealInNetwork(settings.hidden)
    # 通常のAdamが使うsqrtは、process内の最初の1回だけ丸めが変わることがあり、
    # 再実行で重みが一致しない。fusedは計算式が同じで、その関数を使わない。
    optimizer = torch.optim.Adam(
        network.parameters(), lr=settings.learning_rate, fused=True
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda done: 0.5 * (1 + math.cos(math.pi * done / settings.updates)) + 0.01,
    )
    averaged = copy.deepcopy(network)
    size = min(settings.batch, len(rows))
    batches: list[Tensor] = []
    history: list[dict[str, object]] = []
    best, best_state, total = math.inf, None, 0.0
    for update in range(1, settings.updates + 1):
        if not batches:
            shuffled = torch.randperm(len(rows), generator=order)
            batches = [b for b in shuffled.split(size) if len(b) == size]
        # 行番号の順に読むと、fileの読み込みが速い。学習の結果は順番によらない。
        loss = _loss(network, rows, batches.pop().sort().values)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(averaged.parameters()),
                list(network.parameters()),
                1 / min(update, _AVERAGED_UPDATES),
            )
        total += float(loss.detach())
        if time.monotonic() > deadline:
            raise TimeoutError("the training time limit was exceeded")
        if update % settings.evaluate_every and update != settings.updates:
            continue
        averaged.eval()
        score = evaluate(averaged)
        since = (update - 1) % settings.evaluate_every + 1
        record = {"update": update, "train_loss": total / since, "select": score}
        if not (math.isfinite(score) and math.isfinite(total)):
            raise FloatingPointError(f"a loss is not finite: {record}")
        history.append(record)
        log(record)
        total = 0.0
        if score < best:
            best = score
            best_state = {k: v.clone() for k, v in averaged.state_dict().items()}
    averaged.load_state_dict(best_state)
    averaged.eval()
    return averaged, history


__all__ = [
    "RowSet",
    "TrainingSettings",
    "band_mean_points",
    "column",
    "load_rows",
    "train",
    "write_rows",
]
