"""区分（層×巡目）ごとの補正を、学習に使っていない対局から決める。PyTorchが必要。

補正の形は`network.DealInNetwork`が持つ。ここでは係数だけを、切れる牌の最終的な
放銃率（聴牌確率×待ち形の確率）の対数損失が小さくなるように決める。
"""

import copy
from collections.abc import Callable

import torch
from torch import Tensor

from lisjong.deal_in.estimate import BAND_COUNT, DealInShape
from lisjong.deal_in.network import (
    CELL_COUNT,
    DealInNetwork,
    log_wait_total,
    shift_shapes,
)
from lisjong.deal_in.scoring import iterate_rows
from lisjong.deal_in.training import RowSet, column

_SHAPES = len(DealInShape)
_PENALTY = 1e-4
"""例のほとんどない待ち形や点数帯の係数が、極端な値になるのを防ぐ。"""


def _sampling(cell: int) -> int:
    """ロンできない牌を何分の1だけ使うか。ダマは件数が多い。重みで元へ戻す。"""
    return 8 if cell >= CELL_COUNT - 3 else 2


def _minimize(start: Tensor, function: Callable[[Tensor], Tensor]) -> Tensor:
    value = start.double().clone().requires_grad_()
    optimizer = torch.optim.LBFGS(
        [value],
        max_iter=40,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = function(value)
        loss.backward()
        return loss

    optimizer.step(closure)
    if not torch.isfinite(value).all():
        raise FloatingPointError("a calibration value is not finite")
    return value.detach()


@torch.no_grad()
def _collect(
    network: DealInNetwork, rows: RowSet
) -> tuple[list[list[Tensor]], list[list[Tensor]], list[list[Tensor]]]:
    """区分ごとの、聴牌（行）・待ち形（切れる牌）・点数帯（ロンできる牌）の材料。"""
    generator = torch.Generator().manual_seed(1)
    tenpai, shapes, bands = (
        [([], [], [], [], [])[:size] for _ in range(CELL_COUNT)] for size in (2, 5, 2)
    )
    for index, batch in iterate_rows(rows):
        hidden = network.embed(column(batch, "features"))
        cell = network.cells(hidden)
        logit = network.tenpai_logits(hidden)
        log = network.shape_log_probabilities(hidden, column(batch, "possible"))
        wait_total = log_wait_total(log.double())
        used = column(batch, "discardable").bool()
        label = column(batch, "label")
        position, rons = rows.rons_of(index)
        tile, shape = rons[:, 0].long(), rons[:, 1].long() - 1
        keep = column(batch, "discardable37").bool()[position, tile]
        owners, place = position.unique_consecutive(return_inverse=True)
        band = network.band_logits(hidden[owners])[place, tile, shape][keep]
        band_cell, band_truth = cell[position][keep], rons[keep, 2 : 2 + BAND_COUNT]
        for number in cell.unique().tolist():
            mine = cell == number
            tiles = used & mine.unsqueeze(1)
            owner = tiles.nonzero()[:, 0]
            answer = label[tiles].long()
            step = _sampling(number)
            chosen = (answer > 0) | (
                torch.rand(len(answer), generator=generator) < 1 / step
            )
            weight = torch.where(answer > 0, 1.0, float(step))
            in_band = band_cell == number
            for store, values in (
                (tenpai, (logit[mine], column(batch, "tenpai")[mine])),
                (shapes, (log[tiles], logit[owner], wait_total[owner], answer, weight)),
                (bands, (band[in_band], band_truth[in_band])),
            ):
                for part, value in zip(store[number], values, strict=True):
                    part.append(value[chosen] if store is shapes else value)
    return tenpai, shapes, bands


def calibrate(network: DealInNetwork, rows: RowSet) -> DealInNetwork:
    """補正した複製を返す。`network`は補正前のもの。例のない区分は補正しない。"""
    if network.calibrated:
        raise ValueError("the network is already calibrated")
    result = copy.deepcopy(network)
    tenpai, shapes, bands = _collect(network, rows)
    for cell in range(CELL_COUNT):
        if not shapes[cell][0]:
            continue
        log, logit, wait_total, answer, weight = (
            torch.cat(part) for part in shapes[cell]
        )
        shapes[cell] = []
        log, logit, weight = log.double(), logit.double(), weight.double()
        hit = answer > 0
        if not hit.any():
            continue
        waiting = torch.zeros_like(logit)
        if cell >= 3:  # 立直者の聴牌確率は1なので、補正しない。
            row_logit, truth = (torch.cat(part).double() for part in tenpai[cell])

            def tenpai_loss(v: Tensor, x=row_logit, y=truth) -> Tensor:
                return torch.nn.functional.binary_cross_entropy_with_logits(
                    x * v[1] + v[0], y
                )

            fitted = _minimize(result.tenpai_calibration[cell], tenpai_loss)
            result.tenpai_calibration[cell] = fitted
            waiting = torch.nn.functional.logsigmoid(logit * fitted[1] + fitted[0])

        start = result.shape_calibration[cell].double()

        def shape_loss(
            v: Tensor,
            log=log,
            wait_total=wait_total,
            waiting=waiting,
            answer=answer,
            hit=hit,
            weight=weight,
            start=start,
        ) -> Tensor:
            joint = shift_shapes(log, v, wait_total) + waiting.unsqueeze(1)
            total = joint[:, 1:].exp().sum(1).clamp(max=1 - 1e-9)
            miss = (-total[~hit]).log1p() * weight[~hit]
            right = joint[hit].gather(1, answer[hit].unsqueeze(1))
            loss = -(miss.sum() + right.sum()) / hit.sum()
            return loss + _PENALTY * ((v - start) ** 2).sum()

        result.shape_calibration[cell] = _minimize(start, shape_loss)
        if bands[cell][0] and sum(map(len, bands[cell][0])):
            x, y = (torch.cat(part).double() for part in bands[cell])

            def band_loss(v: Tensor, x=x, y=y) -> Tensor:
                loss = -((x + v).log_softmax(1) * y).sum(1).mean()
                return loss + _PENALTY * (v**2).sum()

            result.band_calibration[cell] = _minimize(
                result.band_calibration[cell], band_loss
            )
    result.calibrated = True
    result.eval()
    return result


__all__ = ["calibrate"]
