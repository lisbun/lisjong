"""放銃率モデルの実験（`deal_in_experiment.py`）で使う行を作る。

対局の選び方・間引き・除外・書き出しを、すべてこのfileと`lisjong`の行作成側に置く。
行は、このfileを含む`row_sources()`と`row_rules()`で照合し、違えば使わない。
"""

import gzip
import hashlib
import io
import json
import platform
import time
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

import lisjong
from lisjong.deal_in.examples import (
    GameRows,
    RowContradiction,
    game_rows,
    write_rows,
)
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
# 実行票の上限（作成は合計3時間、FINALは採点も含めて1時間、ディスクは合計30 GB）の配分。
BUILD_SECONDS = {"TRAIN": 6000, "SELECT": 1200, "CAL": 3600, "FINAL": 3000}
ROW_BYTES = {
    "TRAIN": 85 * 10**8,
    "SELECT": 25 * 10**8,
    "CAL": 90 * 10**8,
    "FINAL": 90 * 10**8,
}
# 行の中身に関わらない、学習・採点側のsource。変えても行は作り直さなくてよい。
LEARNING_SOURCES = {
    f"deal_in/{name}.py"
    for name in ("calibration", "network", "scoring", "training", "__init__")
}


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=1, sort_keys=True)
        file.write("\n")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def usage(started: float) -> dict[str, float]:
    """経過時間と、このprocessの最大メモリ。buildの並列processは含まない。"""
    import resource  # Linuxだけにある

    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "seconds": round(time.monotonic() - started, 1),
        "max_rss_gb": round(own / 1024**2, 2),
    }


def read_text_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def hash_files(files: dict[str, Path]) -> str:
    total = hashlib.sha256()
    for name in sorted(files):
        digest = hashlib.sha256(read_text_bytes(files[name])).hexdigest()
        total.update(f"{name} {digest}\n".encode())
    return total.hexdigest()


def row_sources() -> dict[str, str]:
    """行の中身を決めるもの: 学習・採点側を除く`lisjong`の全source、このfile、native拡張、Python。"""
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
        native.update(f"{path.name} {sha256(path)}\n".encode())
    root = Path(lisjong.__file__).parent
    package = {path.relative_to(root).as_posix(): path for path in root.rglob("*.py")}
    return {
        "lisjong": hash_files(
            {n: path for n, path in package.items() if n not in LEARNING_SOURCES}
        ),
        "rows_tool": hash_files({"deal_in_rows.py": Path(__file__)}),
        "native": native.hexdigest(),
        "python": platform.python_version(),
    }


def row_rules(use: str) -> dict[str, object]:
    """対局と打牌の選び方。CALは、SELECTの並びのどこから取るかも残す。"""
    return {
        "salt": SALT,
        "keep": KEEP[use],
        "days": list(DAYS[use]),
        "order": "SELECT" if use == "CAL" else use,
        "skip": GAMES["SELECT"] if use == "CAL" else 0,
        "count": GAMES[use],
    }


def read_excluded(path: Path) -> list[str]:
    """教材などに使った対局のID。表記をそろえて並べる。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    ids = {str(uuid.UUID(json.loads(x)["game_id"])) for x in lines if x.strip()}
    if not ids:
        raise SystemExit("STOP: the list of used games is empty")
    return sorted(ids)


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
    if options.exclude is None and not options.rehearsal:
        raise SystemExit("STOP: --exclude is required")
    excluded = read_excluded(options.exclude) if options.exclude is not None else []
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
        "rules": row_rules(options.use),
        "excluded_ids": excluded,
        "zips": hashes,
        "picked": len(picked),
        "excluded": removed,
        "sources": row_sources(),
    }
    index = write_rows(options.out, produced(), info)
    summary = {
        "games": len(index["games"]),
        "rows": sum(game["rows"] for game in index["games"]),
        "rons": sum(game["rons"] for game in index["games"]),
        "skipped_opening": sum(game["skipped_opening"] for game in index["games"]),
        "unreadable": dict(failures),
        "excluded": removed,
        "bytes": (options.out / "rows.u8").stat().st_size,
        **usage(started),
    }
    write_json(options.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
