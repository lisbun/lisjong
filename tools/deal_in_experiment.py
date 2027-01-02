"""放銃率モデルの実行票（lisbun/lisjong#421、実行票v4）を、手順ごとに実行する。

```text
build   日次ZIPから対局を選び、学習・採点用の行を作る
train   実行票の学習を1回行い、経過と網を保存する
freeze  区分ごとの補正を決め、予測の組の境界と、判定に使う全fileのhashを固定する
judge   凍結したmodelを、FINALの行で1回だけ判定する
```

通信はしない。牌譜・行・重みはGitに入れない。条件は実行票の値をこのfileに固定し、
引数で変えられるのは場所と並列数、除外する対局の一覧だけにする。行の作成は
`deal_in_rows.py`にある。`--rehearsal`はTRAINの先頭100対局で全工程を試すための小さい
条件で、出力に印を付け、本番の凍結には使えない。
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import TextIO

from deal_in_rows import (
    GAMES,
    LEARNING_SOURCES,
    build,
    hash_files,
    row_rules,
    row_sources,
    sha256,
    usage,
    write_json,
)

import lisjong
from lisjong.deal_in import calibration, network, scoring, training

SEED = 421_001
RUN = "linear-cell"
CALIBRATED = "calibrated"
TRAINING_SECONDS = 6 * 3600
THREADS = 8
"""計算の分け方で丸めが変わり、学習結果も変わるので、環境によらず固定する。"""
FINAL_SECONDS = 3600
MEMORY_GB = 12.0


def _check_limits(started: float, seconds: float) -> None:
    used = usage(started)
    if used["seconds"] > seconds or used["max_rss_gb"] > MEMORY_GB:
        raise SystemExit(f"STOP: a limit was exceeded {used}")


def _source_hashes() -> dict[str, str]:
    """判定の結果を決めるもの: 行のsourceに、学習・採点側、このfile、PyTorchの版を加える。"""
    import torch

    root = Path(lisjong.__file__).parent
    return {
        **row_sources(),
        "learning": hash_files({name: root / name for name in LEARNING_SOURCES}),
        "tool": hash_files({"deal_in_experiment.py": Path(__file__)}),
        "torch": torch.__version__,
    }


def _info(path: Path) -> dict:
    return json.loads((path / "index.json").read_text(encoding="utf-8"))["info"]


def _check_rows(path: Path, use: str, rehearsal: bool) -> None:
    info = _info(path)
    if (info["use"], info["rehearsal"]) != (use, rehearsal):
        raise SystemExit(f"STOP: {path} is not {use} (rehearsal={rehearsal})")
    if info["sources"] != row_sources() or info["rules"] != row_rules(use):
        raise SystemExit(f"STOP: {path} was built by different sources")


def _game_ids(path: Path) -> set[str]:
    index = json.loads((path / "index.json").read_text(encoding="utf-8"))
    return {game["id"] for game in index["games"]}


def _other_rows(options, use: str) -> Path:
    """SELECTかCALの行。rehearsalではどちらも読まず、TRAINの100対局で代用する。"""
    path = getattr(options, use.lower())
    if options.rehearsal:
        if path is not None:
            raise SystemExit(f"STOP: the rehearsal must not read {use}")
        return options.train
    if path is None:
        raise SystemExit(f"STOP: --{use.lower()} is required")
    _check_rows(path, use, False)
    if _game_ids(path) & _game_ids(options.train):
        raise SystemExit(f"STOP: TRAIN and {use} overlap")
    return path


def _settings(rehearsal: bool) -> training.TrainingSettings:
    limits = {"updates": 150, "evaluate_every": 50} if rehearsal else {}
    return training.TrainingSettings((), SEED, **limits)


def _make_repeatable() -> None:
    import torch

    torch.set_num_threads(THREADS)
    # 要素ごとの関数は、process内の最初の1回だけ丸めが変わることがあるので、空で呼ぶ。
    for dtype in (torch.float32, torch.float64):
        values = torch.full((300_000,), 0.5, dtype=dtype)
        for function in (torch.sqrt, torch.exp, torch.log, torch.log1p, torch.sigmoid):
            function(values)


def train(options) -> None:
    started = time.monotonic()
    _make_repeatable()
    _check_rows(options.train, "TRAIN", options.rehearsal)
    select_path = _other_rows(options, "SELECT")
    options.out.mkdir()
    rows = training.load_rows(options.train)
    select = training.load_rows(select_path)
    table = scoring.RateTable.from_rows(rows)
    base = scoring.cell_log_losses(
        select, lambda batch: scoring.table_deal_in(table, batch)
    )

    def log(record) -> None:
        seconds = round(time.monotonic() - started, 1)
        print(json.dumps({"seconds": seconds, **record}), flush=True)
        _check_limits(started, TRAINING_SECONDS)

    result, history = training.train(
        rows,
        _settings(options.rehearsal),
        lambda net: scoring.selection_score(net, select, base),
        deadline=started + TRAINING_SECONDS,
        log=log,
    )
    model = network.save_model(
        options.out / RUN, result, training.band_mean_points(rows)
    )
    report = {
        "rehearsal": options.rehearsal,
        "train_index_sha256": sha256(options.train / "index.json"),
        "select_index_sha256": sha256(select_path / "index.json"),
        "base_losses": dict(zip(scoring.CELLS, base.tolist(), strict=True)),
        "identity": model.identity,
        "history": history,
        "usage": usage(started),
    }
    write_json(options.out / "report.json", report)
    print(json.dumps(report["usage"]))


def freeze(options) -> None:
    started = time.monotonic()
    _make_repeatable()
    _check_rows(options.train, "TRAIN", options.rehearsal)
    select_path = _other_rows(options, "SELECT")
    cal_path = _other_rows(options, "CAL")
    if not options.rehearsal and _game_ids(select_path) & _game_ids(cal_path):
        raise SystemExit("STOP: SELECT and CAL overlap")
    report = json.loads((options.runs / "report.json").read_text(encoding="utf-8"))
    if report["rehearsal"] != options.rehearsal:
        raise SystemExit("STOP: the runs are not from this mode")
    for name, path in (("train", options.train), ("select", select_path)):
        if report[f"{name}_index_sha256"] != sha256(path / "index.json"):
            raise SystemExit(f"STOP: the runs used other {name.upper()} rows")
    excluded = _info(options.train)["excluded_ids"]
    for path in (select_path, cal_path):
        if _info(path)["excluded_ids"] != excluded:
            raise SystemExit("STOP: the rows were built with different excluded games")
    if _info(select_path)["zips"] != _info(cal_path)["zips"]:
        raise SystemExit("STOP: SELECT and CAL came from different archives")
    trained = network.load_model(options.runs / RUN)
    if trained.identity != report["identity"]:
        raise SystemExit("STOP: the model differs from the report")
    model = network.save_model(
        options.runs / CALIBRATED,
        calibration.calibrate(trained.network, training.load_rows(cal_path)),
        trained.band_means,
    )
    table = scoring.RateTable.from_rows(training.load_rows(options.train))
    frozen = {
        "schema": "deal-in-freeze-v2",
        "rehearsal": options.rehearsal,
        "model": model.identity,
        "game_ids": sorted(
            _game_ids(options.train) | _game_ids(select_path) | _game_ids(cal_path)
        ),
        "excluded_ids": excluded,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "edges": scoring.group_edges(
            model.network,
            training.load_rows(select_path),
            scale=GAMES["FINAL"] / GAMES["SELECT"],
        ),
        "table": {
            "deal_in": table.deal_in.tolist(),
            "tenpai": table.tenpai.tolist(),
            "points": table.points.tolist(),
        },
        "sources": _source_hashes(),
        "report_sha256": sha256(options.runs / "report.json"),
        "train_index_sha256": sha256(options.train / "index.json"),
        "select_index_sha256": sha256(select_path / "index.json"),
        "cal_index_sha256": sha256(cal_path / "index.json"),
    }
    write_json(options.out, frozen)
    print(
        json.dumps(
            {
                "model": model.identity,
                "freeze_sha256": sha256(options.out),
                "seconds": usage(started)["seconds"],
            }
        )
    )


def _start(path: Path, finished: Path, rows_hash: str) -> TextIO:
    """判定を始めた印を付ける。返したfileを閉じるまで、同時に始めた判定を止める。"""
    import fcntl  # Linuxだけにある

    file = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("STOP: another judgement is running") from None
    # 排他の後に見る。先に見ると、別の判定が終わった直後にもう1回できてしまう。
    if finished.exists():
        raise SystemExit("STOP: this freeze was already judged")
    file.seek(0)
    written = file.read()
    if written not in ("", rows_hash):
        raise SystemExit("STOP: this freeze was started with other rows")
    if not written:
        file.write(rows_hash)
        file.flush()
    return file


def judge(options) -> None:
    import torch

    started = time.monotonic()
    _make_repeatable()
    if sha256(options.freeze) != options.freeze_sha256:
        raise SystemExit("STOP: the freeze file differs from the recorded hash")
    frozen = json.loads(options.freeze.read_text(encoding="utf-8"))
    if frozen["rehearsal"] != options.rehearsal:
        raise SystemExit("STOP: the freeze is not from this mode")
    if frozen["sources"] != _source_hashes():
        raise SystemExit("STOP: the sources changed after the freeze")
    use = "TRAIN" if options.rehearsal else "FINAL"
    _check_rows(options.rows, use, options.rehearsal)
    if _info(options.rows)["excluded_ids"] != frozen["excluded_ids"]:
        raise SystemExit("STOP: FINAL was built with different excluded games")
    games = _game_ids(options.rows)
    if games & set(frozen["excluded_ids"]):
        raise SystemExit("STOP: FINAL has a game used elsewhere")
    if not options.rehearsal and games & set(frozen["game_ids"]):
        raise SystemExit("STOP: FINAL overlaps the development games")
    summary = json.loads((options.rows / "summary.json").read_text(encoding="utf-8"))
    seconds = FINAL_SECONDS - summary["seconds"]
    # 1つの凍結で判定は1回だけ。印は凍結fileの隣に置き、`--out`を変えても止める。
    # 途中で止まった時は、同じ行での再実行だけを認める。
    begun = options.freeze.with_suffix(".started")
    finished = options.freeze.with_suffix(".judged")
    if options.out.exists():
        raise SystemExit("STOP: this freeze was already judged")
    rows_hash = sha256(options.rows / "index.json")
    lock = _start(begun, finished, rows_hash)
    model = network.load_model(options.runs / CALIBRATED)
    if model.identity != frozen["model"]:
        raise SystemExit("STOP: the model differs from the freeze")
    table = scoring.RateTable(
        **{
            name: torch.tensor(value, dtype=torch.float64)
            for name, value in frozen["table"].items()
        }
    )
    rows = training.load_rows(options.rows)
    stats = scoring.statistics(
        model.network, model.band_means, table, frozen["edges"], rows
    )
    cells = scoring.judge(stats, frozen["edges"])
    # 参考の値。合否には使わない。
    reference = {"rank_quality": scoring.rank_quality(model.network, rows)}
    _check_limits(started, seconds)
    result = {
        "rehearsal": options.rehearsal,
        "freeze_sha256": options.freeze_sha256,
        "rows": _info(options.rows),
        "rows_index_sha256": rows_hash,
        "games": rows.game_count,
        "cells": cells,
        "reference": reference,
        "usage": usage(started),
    }
    write_json(options.out, result)
    finished.write_text(sha256(options.out), encoding="utf-8")
    lock.close()
    for name, cell in cells.items():
        failed = [check for check, passed in cell["checks"].items() if not passed]
        print(
            f"{name:14} {'PROVIDED' if cell['provided'] else 'not provided'} "
            f"rounds={cell['rounds']:.0f} ratio={cell['deal_in']['ratio']:.3f} "
            f"failed={failed}"
        )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)

    def command(name, function, *paths):
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument("--rehearsal", action="store_true")
        for path in paths:
            sub.add_argument(f"--{path}", type=Path, required=True)
        return sub

    sub = command("build", build, "out")
    sub.add_argument("--use", choices=tuple(GAMES), required=True)
    sub.add_argument("--workers", type=int, default=6)
    sub.add_argument("--exclude", type=Path, help="教材などに使った対局の一覧")
    sub.add_argument("zips", type=Path, nargs="+")
    sub = command("train", train, "train", "out")
    sub.add_argument("--select", type=Path)
    sub = command("freeze", freeze, "train", "runs", "out")
    sub.add_argument("--select", type=Path)
    sub.add_argument("--cal", type=Path)
    sub = command("judge", judge, "freeze", "runs", "rows", "out")
    sub.add_argument("--freeze-sha256", required=True)
    options = parser.parse_args(arguments)
    options.function(options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
