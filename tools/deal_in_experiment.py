"""放銃率モデルの実行票（lisbun/lisjong#421、実行票v3）を、手順ごとに実行する。

```text
build   日次ZIPから対局を選び、学習・採点用の行を作る
train   実行票の学習を1回行い、経過と網を保存する
freeze  区分ごとの補正を決め、予測の組の境界と、判定に使う全fileのhashを固定する
judge   凍結したmodelを、FINALの行で1回だけ判定する
```

通信はしない。牌譜・行・重みはGitに入れない。条件は実行票の値をこのfileに固定し、
引数で変えられるのは場所と並列数だけにする。`--rehearsal`はTRAINの先頭100対局で
全工程を試すための小さい条件で、出力に印を付け、本番の凍結には使えない。
"""

import argparse
import gzip
import hashlib
import io
import json
import platform
import sys
import time
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

import lisjong
from lisjong.deal_in import calibration, network, scoring, training
from lisjong.deal_in.examples import GameRows, RowContradiction, game_rows
from lisjong.records.mjai_events import MjaiReplayError

SALT = "lisjong-421-train-v1"
KEEP = {"TRAIN": 4, "SELECT": 1, "CAL": 1, "FINAL": 1}
DAYS = {
    "TRAIN": tuple(f"2026-12-{day}" for day in range(13, 23)),
    "SELECT": ("2026-12-23", "2026-12-24", "2026-12-25"),
    "CAL": ("2026-12-23", "2026-12-24", "2026-12-25"),
    "FINAL": ("2026-12-26",),
}
GAMES = {"TRAIN": 16_000, "SELECT": 1_000, "CAL": 4_000, "FINAL": 4_000}
"""CALは、SELECTと同じ並びで、SELECTの直後から取る。"""
REHEARSAL_GAMES = 100
UNREADABLE_LIMIT = 0.001
SEED = 421_001
RUN = "linear-cell"
CALIBRATED = "calibrated"
TRAINING_SECONDS = 6 * 3600
THREADS = 8
"""計算の分け方で丸めが変わり、学習結果も変わるので、環境によらず固定する。"""
# 実行票の上限（作成は合計3時間、FINALは採点も含めて1時間、ディスクは合計30 GB）の配分。
BUILD_SECONDS = {"TRAIN": 6000, "SELECT": 1200, "CAL": 3600, "FINAL": 3000}
FINAL_SECONDS = 3600
ROW_BYTES = {
    "TRAIN": 85 * 10**8,
    "SELECT": 25 * 10**8,
    "CAL": 90 * 10**8,
    "FINAL": 90 * 10**8,
}
MEMORY_GB = 12.0


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=1, sort_keys=True)
        file.write("\n")


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _usage(started: float) -> dict[str, float]:
    """経過時間と、このprocessの最大メモリ。buildの並列processは含まない。"""
    import resource  # Linuxだけにある

    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "seconds": round(time.monotonic() - started, 1),
        "max_rss_gb": round(own / 1024**2, 2),
    }


def _check_limits(started: float, seconds: float) -> None:
    usage = _usage(started)
    if usage["seconds"] > seconds or usage["max_rss_gb"] > MEMORY_GB:
        raise SystemExit(f"STOP: a limit was exceeded {usage}")


# 行の中身に関わらない、学習・採点側のsource。変えても行は作り直さなくてよい。
LEARNING_SOURCES = {
    f"deal_in/{name}.py"
    for name in ("calibration", "network", "scoring", "training", "__init__")
}


def _text(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def _row_sources() -> dict[str, str]:
    """行の中身を決めるもの: 学習・採点側を除く`lisjong`の全source、native拡張、Pythonの版。

    対局の選び方と間引きは、このfileの定数で決まるので、行の`info`に値で残す。
    """
    import _lisjong_native

    # 入口の`__init__.py`だけでなく、計算本体の共有ライブラリも含める。
    entry = Path(_lisjong_native.__file__)
    files = [entry]
    if entry.name == "__init__.py":
        files = sorted(p for p in entry.parent.iterdir() if p.is_file())
    if not any(path.suffix in (".so", ".pyd") for path in files):
        raise SystemExit("STOP: the native library was not found")
    native = hashlib.sha256()
    for path in files:
        native.update(f"{path.name} {_sha256(path)}\n".encode())

    root = Path(lisjong.__file__).parent
    package = hashlib.sha256()
    for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).parts):
        name = path.relative_to(root).as_posix()
        if name not in LEARNING_SOURCES:
            package.update(
                f"{name} {hashlib.sha256(_text(path)).hexdigest()}\n".encode()
            )
    return {
        "lisjong": package.hexdigest(),
        "native": native.hexdigest(),
        "python": platform.python_version(),
    }


def _source_hashes() -> dict[str, str]:
    """判定の結果を決めるもの: 行のsourceに、学習・採点側、このfile、PyTorchの版を加える。"""
    import torch

    root = Path(lisjong.__file__).parent
    learning = hashlib.sha256()
    for name in sorted(LEARNING_SOURCES):
        learning.update(
            f"{name} {hashlib.sha256(_text(root / name)).hexdigest()}\n".encode()
        )
    return {
        **_row_sources(),
        "learning": learning.hexdigest(),
        "tool": hashlib.sha256(_text(Path(__file__))).hexdigest(),
        "torch": torch.__version__,
    }


def _row_rules(use: str) -> dict[str, object]:
    return {
        "salt": SALT,
        "keep": KEEP[use],
        "days": list(DAYS[use]),
        "count": GAMES[use],
    }


def select_games(
    days: list[tuple[str, list[str]]], use: str, count: int
) -> list[tuple[str, str]]:
    """各日をhash順に並べ、日を順に回って1つずつ取る。先頭のK個も各日から同数になる。"""
    ordered = [
        [
            (day, game)
            for game in sorted(
                games,
                key=lambda g: hashlib.sha256(f"{SALT}:{use}:{g}".encode()).digest(),
            )
        ]
        for day, games in days
    ]
    picked = [item for turn in zip_longest(*ordered) for item in turn if item][:count]
    if len(picked) < count:
        raise SystemExit(f"STOP: only {len(picked)} games for {use}")
    return picked


def picked_games(days: list[tuple[str, list[str]]], use: str) -> list[tuple[str, str]]:
    if use != "CAL":
        return select_games(days, use, GAMES[use])
    skip = GAMES["SELECT"]
    return select_games(days, "SELECT", skip + GAMES["CAL"])[skip:]


def _eligible(archive: zipfile.ZipFile) -> tuple[str, list[str]]:
    index = json.loads(archive.read("games.json"))
    games = [
        str(uuid.UUID(game["game_uuid"]))
        for game in index["games"]
        if game["player_count"] == 4
        and not any(p["is_disconnected"] or p["is_penalized"] for p in game["players"])
    ]
    if len(set(games)) != len(games):
        raise SystemExit("STOP: duplicate games in a day")
    return index["date"], games


def _build_game(task: tuple[str, bytes, int]) -> GameRows | str:
    """1対局の行、または読めなかった理由。正解と規則の矛盾は、止めるため例外のまま返す。"""
    game_id, raw, keep = task
    try:
        lines = gzip.decompress(raw).decode().splitlines()
        events = [json.loads(line) for line in lines if line.strip()]
        return game_rows(events, game_id, salt=f"{SALT}:decision", keep=keep)
    except RowContradiction:
        raise
    except MjaiReplayError as error:
        return error.reason.value
    except (ValueError, OSError, EOFError) as error:
        return f"{type(error).__name__}: {error}"[:200]


def build(options) -> None:
    started = time.monotonic()
    archives = {}
    days = []
    hashes = {}
    for path in options.zips:
        data = path.read_bytes()
        archive = zipfile.ZipFile(io.BytesIO(data))
        day, games = _eligible(archive)
        if day in archives:
            raise SystemExit("STOP: the same day was given twice")
        archives[day] = archive
        days.append((day, games))
        hashes[day] = hashlib.sha256(data).hexdigest()
    days.sort()
    given = tuple(day for day, _ in days)
    if given != DAYS[options.use]:
        raise SystemExit(f"STOP: {options.use} needs exactly {DAYS[options.use]}")
    if options.rehearsal and options.use != "TRAIN":
        raise SystemExit("STOP: the rehearsal uses only TRAIN")
    # rehearsalも本番と同じ並びから取り、先頭の100対局だけを使う。
    excluded = set()
    if options.exclude is not None:
        lines = options.exclude.read_text(encoding="utf-8").splitlines()
        excluded = {json.loads(line)["game_id"] for line in lines if line.strip()}
    before = sum(len(games) for _, games in days)
    days = [(day, [g for g in games if g not in excluded]) for day, games in days]
    removed = before - sum(len(games) for _, games in days)
    picked = picked_games(days, options.use)
    if options.rehearsal:
        picked = picked[:REHEARSAL_GAMES]
    failures: Counter[str] = Counter()
    keep = KEEP[options.use]

    def produced():
        size = 0
        tasks = (
            (game, archives[day].read(f"logs/{game}.jsonl.gz"), keep)
            for day, game in picked
        )
        with ProcessPoolExecutor(options.workers) as pool:
            window = pool.map(_build_game, tasks, chunksize=4, buffersize=64)
            for (_, game), result in zip(picked, window, strict=True):
                if time.monotonic() - started > BUILD_SECONDS[options.use]:
                    raise SystemExit("STOP: the build time limit was exceeded")
                if isinstance(result, str):
                    failures[result] += 1
                    if sum(failures.values()) > UNREADABLE_LIMIT * len(picked):
                        raise SystemExit(f"STOP: unreadable games {dict(failures)}")
                    continue
                size += len(result.rows) + len(result.rons)
                if size > ROW_BYTES[options.use]:
                    raise SystemExit("STOP: the disk limit was exceeded")
                yield game, result

    info = {
        "use": options.use,
        "rehearsal": options.rehearsal,
        "rules": _row_rules(options.use),
        "zips": hashes,
        "picked": len(picked),
        "excluded": removed,
        "sources": _row_sources(),
    }
    index = training.write_rows(options.out, produced(), info)
    summary = {
        "games": len(index["games"]),
        "rows": sum(game["rows"] for game in index["games"]),
        "rons": sum(game["rons"] for game in index["games"]),
        "skipped_opening": sum(game["skipped_opening"] for game in index["games"]),
        "unreadable": dict(failures),
        "excluded": removed,
        "bytes": (options.out / "rows.u8").stat().st_size,
        **_usage(started),
    }
    _write_json(options.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def _info(path: Path) -> dict:
    return json.loads((path / "index.json").read_text(encoding="utf-8"))["info"]


def _check_rows(path: Path, use: str, rehearsal: bool) -> None:
    info = _info(path)
    if (info["use"], info["rehearsal"]) != (use, rehearsal):
        raise SystemExit(f"STOP: {path} is not {use} (rehearsal={rehearsal})")
    if info["sources"] != _row_sources() or info["rules"] != _row_rules(use):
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
        "train": _info(options.train),
        "base_losses": dict(zip(scoring.CELLS, base.tolist(), strict=True)),
        "identity": model.identity,
        "history": history,
        "usage": _usage(started),
    }
    _write_json(options.out / "report.json", report)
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
    if report["train"] != _info(options.train):
        raise SystemExit("STOP: the runs used other rows")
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
        "report_sha256": _sha256(options.runs / "report.json"),
        "train_index_sha256": _sha256(options.train / "index.json"),
        "select_index_sha256": _sha256(select_path / "index.json"),
        "cal_index_sha256": _sha256(cal_path / "index.json"),
    }
    _write_json(options.out, frozen)
    print(
        json.dumps(
            {
                "model": model.identity,
                "freeze_sha256": _sha256(options.out),
                "seconds": _usage(started)["seconds"],
            }
        )
    )


def judge(options) -> None:
    import torch

    started = time.monotonic()
    _make_repeatable()
    if _sha256(options.freeze) != options.freeze_sha256:
        raise SystemExit("STOP: the freeze file differs from the recorded hash")
    frozen = json.loads(options.freeze.read_text(encoding="utf-8"))
    if frozen["rehearsal"] != options.rehearsal:
        raise SystemExit("STOP: the freeze is not from this mode")
    if frozen["sources"] != _source_hashes():
        raise SystemExit("STOP: the sources changed after the freeze")
    use = "TRAIN" if options.rehearsal else "FINAL"
    _check_rows(options.rows, use, options.rehearsal)
    if not options.rehearsal and _game_ids(options.rows) & set(frozen["game_ids"]):
        raise SystemExit("STOP: FINAL overlaps the development games")
    summary = json.loads((options.rows / "summary.json").read_text(encoding="utf-8"))
    seconds = FINAL_SECONDS - summary["seconds"]
    # 1つの凍結で判定は1回だけ。印は凍結fileの隣に置き、`--out`を変えても止める。
    # 途中で止まった時は、同じ行での再実行だけを認める。
    begun = options.freeze.with_suffix(".started")
    finished = options.freeze.with_suffix(".judged")
    if finished.exists() or options.out.exists():
        raise SystemExit("STOP: this freeze was already judged")
    rows_hash = _sha256(options.rows / "index.json")
    if begun.exists() and begun.read_text(encoding="utf-8") != rows_hash:
        raise SystemExit("STOP: this freeze was started with other rows")
    begun.write_text(rows_hash, encoding="utf-8")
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
        "usage": _usage(started),
    }
    _write_json(options.out, result)
    finished.write_text(_sha256(options.out), encoding="utf-8")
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
