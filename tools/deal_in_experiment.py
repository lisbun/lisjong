"""放銃率モデルの実行票（lisbun/lisjong#421、実行票v2）を、手順ごとに実行する。

```text
build   日次ZIPから対局を選び、学習・採点用の行を作る
train   実行票の6回の学習を行い、経過と網を保存する
freeze  候補を1つ選び、予測の組の境界と、判定に使う全fileのhashを固定する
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
from lisjong.deal_in import network, scoring, training
from lisjong.deal_in.examples import GameRows, RowContradiction, game_rows
from lisjong.records.mjai_events import MjaiReplayError

SALT = "lisjong-421-train-v1"
KEEP = {"TRAIN": 4, "SELECT": 1, "FINAL": 1}
DAYS = {
    "TRAIN": tuple(f"2026-12-{day}" for day in range(13, 23)),
    "SELECT": ("2026-12-23", "2026-12-24", "2026-12-25"),
}
GAMES = {"TRAIN": 16_000, "SELECT": 1_000, "FINAL": 4_000}
REHEARSAL_GAMES = 100
UNREADABLE_LIMIT = 0.001
SEEDS = (421_001, 421_002, 421_003)
MLP = (256, 256)
SIZES = (1_000, 4_000, 16_000)
LINEAR_MARGIN = 0.01
TRAINING_SECONDS = 6 * 3600
THREADS = 8
"""計算の分け方で丸めが変わり、学習結果も変わるので、環境によらず固定する。"""
# 実行票の上限（作成は合計3時間、FINALは採点も含めて1時間、ディスクは合計20 GB）の配分。
BUILD_SECONDS = {"TRAIN": 9000, "SELECT": 1800, "FINAL": 3000}
FINAL_SECONDS = 3600
ROW_BYTES = {"TRAIN": 10 * 10**9, "SELECT": 25 * 10**8, "FINAL": 75 * 10**8}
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


def _source_hashes() -> dict[str, str]:
    """結果を決めるもの: `lisjong`の全source、このfile、native拡張、PythonとPyTorchの版。"""
    import _lisjong_native
    import torch

    def text(path: Path) -> bytes:
        return path.read_bytes().replace(b"\r\n", b"\n")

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
        package.update(f"{name} {hashlib.sha256(text(path)).hexdigest()}\n".encode())
    return {
        "lisjong": package.hexdigest(),
        "tool": hashlib.sha256(text(Path(__file__))).hexdigest(),
        "native": native.hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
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
    if options.use == "FINAL":
        if len(given) != 1 or given[0] <= max(DAYS["SELECT"]):
            raise SystemExit("STOP: FINAL needs one day after the development days")
    elif given != DAYS[options.use]:
        raise SystemExit(f"STOP: {options.use} needs exactly {DAYS[options.use]}")
    if options.rehearsal and options.use != "TRAIN":
        raise SystemExit("STOP: the rehearsal uses only TRAIN")
    # rehearsalも本番と同じ並びから取り、先頭の100対局だけを使う。
    picked = select_games(days, options.use, GAMES[options.use])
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
        "keep": keep,
        "zips": hashes,
        "picked": len(picked),
        "sources": _source_hashes(),
    }
    index = training.write_rows(options.out, produced(), info)
    summary = {
        "games": len(index["games"]),
        "rows": sum(game["rows"] for game in index["games"]),
        "rons": sum(game["rons"] for game in index["games"]),
        "skipped_opening": sum(game["skipped_opening"] for game in index["games"]),
        "unreadable": dict(failures),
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
    if info["sources"] != _source_hashes():
        raise SystemExit(f"STOP: {path} was built by different sources")


def _game_ids(path: Path) -> set[str]:
    index = json.loads((path / "index.json").read_text(encoding="utf-8"))
    return {game["id"] for game in index["games"]}


def _select_rows(options) -> Path:
    """SELECTの行。rehearsalではSELECTを読まず、TRAINの100対局で代用する。"""
    if options.rehearsal:
        if options.select is not None:
            raise SystemExit("STOP: the rehearsal must not read SELECT")
        return options.train
    if options.select is None:
        raise SystemExit("STOP: --select is required")
    _check_rows(options.select, "SELECT", False)
    if _game_ids(options.select) & _game_ids(options.train):
        raise SystemExit("STOP: TRAIN and SELECT overlap")
    return options.select


def _plan(rehearsal: bool) -> list[tuple[str, int, training.TrainingSettings]]:
    limits = {"updates": 150, "evaluate_every": 50} if rehearsal else {}
    sizes = (25, 50, 100) if rehearsal else SIZES
    runs = [(MLP, size, SEEDS[0]) for size in sizes]
    runs += [(MLP, sizes[-1], seed) for seed in SEEDS[1:]]
    runs += [((), sizes[-1], SEEDS[0])]
    return [
        (
            f"{'mlp' if hidden else 'linear'}-{size}-{seed}",
            size,
            training.TrainingSettings(hidden, seed, **limits),
        )
        for hidden, size, seed in runs
    ]


def _used_games(rows: training.RowSet, size: int) -> int:
    """読めない対局を除いた後の数。`size`に足りなければ、ある分だけを使う。"""
    return min(size, rows.game_count)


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
    select_path = _select_rows(options)
    options.out.mkdir()
    rows = training.load_rows(options.train)
    select = training.load_rows(select_path)
    table = scoring.RateTable.from_rows(rows)
    base = scoring.cell_log_losses(
        select, lambda batch: scoring.table_deal_in(table, batch)
    )
    means = training.band_mean_points(rows)
    report = {
        "rehearsal": options.rehearsal,
        "train": _info(options.train),
        "base_losses": dict(zip(scoring.CELLS, base.tolist(), strict=True)),
        "runs": {},
    }
    for name, size, settings in _plan(options.rehearsal):
        begun = time.monotonic()

        def log(record, name=name, begun=begun) -> None:
            seconds = round(time.monotonic() - begun, 1)
            print(json.dumps({"run": name, "seconds": seconds, **record}), flush=True)
            _check_limits(started, TRAINING_SECONDS)

        result, history = training.train(
            rows.first_games(_used_games(rows, size)),
            settings,
            lambda net: scoring.selection_score(net, select, base),
            deadline=started + TRAINING_SECONDS,
            log=log,
        )
        model = network.save_model(options.out / name, result, means)
        report["runs"][name] = {
            "identity": model.identity,
            "best": min(record["select"] for record in history),
            "history": history,
            "seconds": round(time.monotonic() - begun, 1),
        }
    report["usage"] = _usage(started)
    _write_json(options.out / "report.json", report)
    print(json.dumps(report["usage"]))


def candidates(largest: int) -> tuple[str, str]:
    """実行票の候補2つ（全結合、線形）。"""
    return f"mlp-{largest}-{SEEDS[0]}", f"linear-{largest}-{SEEDS[0]}"


def choose(best: dict[str, float], largest: int) -> str:
    """候補2つから選ぶ。差が0.01未満なら線形にする。"""
    mlp, linear = candidates(largest)
    return mlp if best[linear] - best[mlp] >= LINEAR_MARGIN else linear


def freeze(options) -> None:
    _make_repeatable()
    _check_rows(options.train, "TRAIN", options.rehearsal)
    select_path = _select_rows(options)
    report = json.loads((options.runs / "report.json").read_text(encoding="utf-8"))
    if report["rehearsal"] != options.rehearsal:
        raise SystemExit("STOP: the runs are not from this mode")
    if report["train"] != _info(options.train):
        raise SystemExit("STOP: the runs used other rows")
    best = {name: run["best"] for name, run in report["runs"].items()}
    largest = REHEARSAL_GAMES if options.rehearsal else SIZES[-1]
    chosen = choose(best, largest)
    model = network.load_model(options.runs / chosen)
    if model.identity != report["runs"][chosen]["identity"]:
        raise SystemExit("STOP: the model differs from the report")
    rows = training.load_rows(options.train)
    select = training.load_rows(select_path)
    table = scoring.RateTable.from_rows(rows)
    frozen = {
        "schema": "deal-in-freeze-v1",
        "rehearsal": options.rehearsal,
        "chosen": chosen,
        "model": model.identity,
        "candidates": {
            name: report["runs"][name]["identity"] for name in candidates(largest)
        },
        "game_ids": sorted(_game_ids(options.train) | _game_ids(select_path)),
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "select_scores": best,
        "edges": scoring.group_edges(
            model.network, select, scale=GAMES["FINAL"] / GAMES["SELECT"]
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
    }
    _write_json(options.out, frozen)
    print(json.dumps({"chosen": chosen, "freeze_sha256": _sha256(options.out)}))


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
    days = _info(options.rows)["zips"]
    if not options.rehearsal and min(days) <= frozen["frozen_at"][:10]:
        raise SystemExit("STOP: the FINAL day must start after the freeze")
    if not options.rehearsal and _game_ids(options.rows) & set(frozen["game_ids"]):
        raise SystemExit("STOP: FINAL overlaps TRAIN or SELECT")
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
    models = {
        name: network.load_model(options.runs / name) for name in frozen["candidates"]
    }
    model = models[frozen["chosen"]]
    if {n: m.identity for n, m in models.items()} != frozen["candidates"]:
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
    for name, candidate in models.items():
        reference[name] = scoring.cell_log_losses(
            rows, lambda b, net=candidate.network: scoring.network_deal_in(net, b)
        ).tolist()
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
    sub.add_argument("zips", type=Path, nargs="+")
    sub = command("train", train, "train", "out")
    sub.add_argument("--select", type=Path)
    sub = command("freeze", freeze, "train", "runs", "out")
    sub.add_argument("--select", type=Path)
    sub = command("judge", judge, "freeze", "runs", "rows", "out")
    sub.add_argument("--freeze-sha256", required=True)
    options = parser.parse_args(arguments)
    options.function(options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
