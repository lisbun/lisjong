"""Miaiの危険度とlisjongの放銃率を、同じ局面で比べるtool（lisbun/lisjong-project#155 第1段階）。

```text
collect  日次ZIPから対局を選び、1対局につき1席の打牌判断で、2つの予測と正解を並べる
fit      開発用の行で、合わせ方の係数を決めて固定する
judge    固定した係数を、判定用の行で1回だけ採点する
```

時間のほとんどはMiaiの計算なので、答えから使う値だけを`--answers`のfolderに残す。放銃率の版が
変わった時は、同じfolderを渡せばMiaiを動かさずに行を作り直せる。

Miai（Miai Mahjong by nanomena、B v2613）は別のprocessとして動かし、その出力から作った物は
Miaiの派生として扱う。`lisjong`の放銃率モデルは呼び出すだけで、学習や補正にMiaiの出力を
使わない。Miaiに渡すのは、判断する席から見える記録だけ。相手の実手牌は正解にだけ使う。

通信はしない。牌譜・重み・行・係数はGitに入れない。Linuxと`ml` extraが必要。
"""

import argparse
import array
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from deal_in_rows import (
    LEARNING_SOURCES,
    hash_files,
    read_excluded,
    row_sources,
    select_games,
    sha256,
    write_json,
)

import lisjong
from lisjong.belief.canonical_axes import tile_type_index
from lisjong.deal_in.estimate import (
    DEAL_IN_TILES,
    CandidateKind,
    DealInCandidate,
    DealInStatus,
)
from lisjong.deal_in.features import (
    LAYERS,
    TURN_BANDS,
    discardable_tiles,
    layer_index,
    turn_band_index,
)
from lisjong.deal_in.provision import provided_deal_in
from lisjong.deal_in.truth import deal_in_truth
from lisjong.policy_contract.riichi import RiichiState
from lisjong.records.discards import recorded_discards

SALT = "lisjong-155-blend-v1"
DAYS = {"FIT": ("2026-12-26", "2026-12-31"), "JUDGE": ()}
"""JUDGEの日は、#421の版が固まり、ユーザーが確認した後に書く。空の間は作れない。"""
UNREADABLE_LIMIT = 0.001

MIAI_BOT = "B"
MIAI_FILES = {
    "model.safetensors": (
        "18fcb4e40aab77cb4d652614c27719f87ad446c97b5a6a218fa3cb1c30ef6a69"
    ),
    "Mikiri-2613-linux-x64/mikiri-cli": (
        "a61fd05583d420659be477cd2d30ed7e943a0d736718a7022a71173d72a3bb81"
    ),
    "Mikiri-2613-linux-x64/mikiri.json": (
        "7ddfeddcaea83c9843156706a66daade9a5738d6dc29e87ae626b3480c0a3871"
    ),
    "Mikiri-2613-linux-x64/libmikiri_c.so": (
        "59719e14c8538cdecd20ebeb477e9ab4cb730fe8ef6e8d085ede15ddbaadf1ea"
    ),
}
MIAI_SECONDS = 900

CELLS = tuple(f"{layer}/{band}" for layer in LAYERS for band in TURN_BANDS)
GROUPS = {"riichi": ("riichi",), "open": ("open1", "open2", "open3"), "dama": ("dama",)}
"""判定の単位。区分ごとの値は参考として残す。"""

COLUMNS = (
    "decision",
    "opponent",  # 判断者から見て 0=下家 1=対面 2=上家
    "cell",
    "tile",  # 34牌種
    "kind",
    "miai",
    "lisjong",
    "points",  # lisjongの、ロンされた時の平均点
    "ron",  # 正解: ロンできるか
    "thrown",  # 実際に切った牌種か
    "ronned",  # 実際にこの相手がロンしたか
    "policy",  # Miaiの方策で、この牌種を切る手の最大の確率
    "chosen",  # Miaiが選ぶ手がこの牌種の打牌か
)
MAIN, CERTAIN_ZERO, OPENING, NOT_PROVIDED = range(4)
"""行の種類。採点するのは`MAIN`だけで、ほかは件数と参考の値に使う。"""

_FIELDS = {
    "start_kyoku": "bakaze kyoku honba kyotaku oya scores dora_marker tehais",
    "tsumo": "actor pai",
    "dahai": "actor pai tsumogiri",
    "chi": "actor target pai consumed",
    "pon": "actor target pai consumed",
    "daiminkan": "actor target pai consumed",
    "ankan": "actor consumed",
    "kakan": "actor pai consumed",
    "dora": "dora_marker",
    "reach": "actor",
    "reach_accepted": "actor",
    "hora": "actor target deltas",
    "ryukyoku": "deltas",
    "end_kyoku": "",
    "end_game": "",
}
_TILE_ROW = {
    name: index
    for index, name in enumerate(
        [f"{rank}{suit}" for suit in "mps" for rank in range(1, 10)]
        + list("ESWNPFC")
        + ["5mr", "5pr", "5sr"]
    )
}
"""Miaiの危険度の行。34牌種の後に赤5の3行が続く。"""


# ---- Miai ----


def visible_to(event: dict, seat: int) -> dict:
    """`seat`から見える項目だけを残す。知らない種類の記録は`KeyError`で止める。"""
    kind = event["type"]
    if kind == "start_game":
        return {"type": kind, "id": seat, "names": list("ABCD")}
    out = {key: event[key] for key in _FIELDS[kind].split() if key in event}
    if kind == "start_kyoku":
        out["tehais"] = [
            hand if index == seat else ["?"] * 13
            for index, hand in enumerate(event["tehais"])
        ]
    if kind == "tsumo" and event["actor"] != seat:
        out["pai"] = "?"
    return {"type": kind, **out}


def check_miai(root: Path) -> None:
    for name, digest in MIAI_FILES.items():
        if sha256(root / name) != digest:
            raise SystemExit(f"STOP: {name} is not the fixed version")


def ask_miai(root: Path, events: list[dict], seat: int) -> dict[int, dict]:
    """自席のツモ・チー・ポンの記録番号ごとの、Miaiの答え。"""
    feed = [visible_to(event, seat) for event in events]
    run = subprocess.run(
        [
            str(root / "Mikiri-2613-linux-x64/mikiri-cli"),
            *("--model", str(root / "model.safetensors")),
            *("--bot", MIAI_BOT, "--seat", str(seat)),
            *("--analyze", "--outcome", "--top-k", "40"),
        ],
        input="".join(json.dumps(event) + "\n" for event in feed),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=MIAI_SECONDS,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OMP_NUM_THREADS": "1"},
    )
    lines = run.stdout.splitlines()
    if len(lines) != len(feed):
        raise ValueError("Miai did not answer every event")
    return {
        index: json.loads(line)
        for index, (event, line) in enumerate(zip(feed, lines, strict=True))
        if event.get("actor") == seat and event["type"] in ("tsumo", "chi", "pon")
    }


def danger_table(answer: dict) -> list[list[float]]:
    """[37行][下家・対面・上家]の放銃率。7分類のうち、先頭の「放銃しない」を除いた和。"""
    danger = answer["tile_danger"]
    shape = (danger["physical_tiles"], danger["opponents"], danger["classes"])
    if shape != (37, 3, 7) or len(danger["probs"]) != 777:
        raise ValueError("unexpected danger layout")
    table = []
    for row in range(37):
        values = []
        for opponent in range(3):
            start = (row * 3 + opponent) * 7
            part = danger["probs"][start : start + 7]
            if min(part) < 0 or abs(sum(part) - 1) > 5e-5:
                raise ValueError("danger is not a distribution")
            values.append(math.fsum(part[1:]))
        table.append(values)
    return table


def discard_policy(answer: dict) -> tuple[dict[int, float], int | None]:
    """牌種ごとの打牌の確率（手出し・ツモ切り・赤の最大）と、選ぶ手が打牌ならその牌種。"""
    policy: dict[int, float] = {}
    options = answer["top_k"]
    for option in options:
        action = option["mjai"]
        if action["type"] == "dahai":
            tile = _TILE_ROW[action["pai"].removesuffix("r")]
            policy[tile] = max(policy.get(tile, 0.0), option["prob"])
    best = max(options, key=lambda option: option["prob"])["mjai"]
    chosen = (
        _TILE_ROW[best["pai"].removesuffix("r")] if best["type"] == "dahai" else None
    )
    return policy, chosen


def used_values(answer: dict) -> tuple:
    """(危険度の表, 牌種ごとの打牌の確率, 選ぶ牌種)。"""
    return danger_table(answer), *discard_policy(answer)


def stored_answers(folder: Path, root: Path, game: str, raw: bytes, seat: int, events):
    """保存した答え。なければMiaiに聞いて保存する。記録・席・Miaiの版が違えば止める。"""
    key = {
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "seat": seat,
        "bot": MIAI_BOT,
        "files": MIAI_FILES,
    }
    path = folder / f"{game}.json.gz"
    if not path.exists():
        answers = ask_miai(root, events, seat)
        values = {i: used_values(a) for i, a in answers.items() if a.get("top_k")}
        # 途中で止まった書きかけを、次の実行で使わないようにする。
        partial = path.with_suffix(".part")
        partial.write_bytes(gzip.compress(json.dumps([key, values]).encode(), mtime=0))
        partial.replace(path)
    found, values = json.loads(gzip.decompress(path.read_bytes()))
    if found != key:
        raise ValueError("the stored answers are for another log, seat or version")
    return {
        int(index): (danger, {int(t): p for t, p in policy.items()}, chosen)
        for index, (danger, policy, chosen) in values.items()
    }


# ---- 行 ----


def _rons_after(events: list[dict], index: int) -> set[int]:
    """`index`の打牌に、実際にロンした席。"""
    seats = set()
    for event in events[index + 1 :]:
        if event["type"] != "hora":
            break
        if event["target"] != event["actor"]:
            seats.add(event["actor"])
    return seats


def game_rows(events: list[dict], seat: int, model, answers: dict[int, tuple]):
    """1対局・1席の行と件数。自分の立直後のツモ切りは、選べないので除く。

    `answers`は記録番号ごとの`used_values`。
    """
    values = array.array("f")
    counts: Counter[str] = Counter()
    decisions = 0
    for discard in recorded_discards(events):
        public = discard.policy_input
        if int(public.self_seat) != seat:
            continue
        if public.players[seat].riichi is RiichiState.ACCEPTED:
            continue
        opened = max(i for i in answers if i < discard.event_index)
        between = {e["type"] for e in events[opened + 1 : discard.event_index]}
        if between - {"reach", "dora", "ankan", "kakan"}:
            raise ValueError("the answer is not for this discard")
        if between & {"ankan", "kakan"}:
            raise ValueError("a kan must be followed by another draw")
        danger, policy, chosen = answers[opened]
        ronned = _rons_after(events, discard.event_index)
        playable = sorted(discardable_tiles(public), key=DEAL_IN_TILES.index)
        # 同じ牌種は1つと数える。通常の5を切れるなら通常の5、赤5だけなら赤5。
        tiles = {}
        for tile in playable:
            tiles.setdefault(tile.tile_type, tile)
        candidates = [DealInCandidate(CandidateKind.DISCARD, t) for t in tiles.values()]
        for state, activity in zip(
            discard.full_states, discard.activities, strict=True
        ):
            opponent = state.opponent
            relative = (int(opponent) - seat) % 4 - 1
            result = provided_deal_in(
                model,
                public,
                opponent,
                activity,
                candidates,
                decision_id=str(discard.event_index),
            )
            opening = (
                result.status is DealInStatus.PROVIDED and result.model_identity is None
            )
            truth = {row.tile: row for row in deal_in_truth(state).rows}
            cell = layer_index(public, opponent) * len(TURN_BANDS) + turn_band_index(
                public
            )
            for row in result.candidates:
                tile = row.candidate.tile
                index = tile_type_index(tile.tile_type)
                ron = truth[tile].shape is not None
                probability = row.probabilities
                rate, points = math.nan, math.nan
                if row.zero_reason is not None and row.zero_reason.is_certain:
                    kind, rate = CERTAIN_ZERO, 0.0
                    if ron:
                        raise ValueError("a certain zero tile can be ronned")
                elif opening:
                    kind, rate = OPENING, 0.0
                elif probability is None:
                    kind = NOT_PROVIDED
                else:
                    kind, rate = MAIN, probability.deal_in
                    points = probability.expected_points / rate if rate else math.nan
                red = 34 + index // 9 if tile.is_red else index
                thrown = discard.tile.tile_type == tile.tile_type
                values.extend(
                    (
                        decisions,
                        relative,
                        cell,
                        index,
                        kind,
                        danger[red][relative],
                        rate,
                        points,
                        ron,
                        thrown,
                        thrown and int(opponent) in ronned,
                        policy.get(index, 0.0),
                        chosen == index,
                    )
                )
                counts[f"kind{kind}"] += 1
        decisions += 1
    counts["decisions"] = decisions
    return values.tobytes(), dict(counts)


_MODEL = None


def _start_worker(model_path: str) -> None:
    global _MODEL
    import torch

    from lisjong.deal_in.network import load_model

    torch.set_num_threads(1)
    _MODEL = load_model(Path(model_path))


def versions(model_path: Path) -> dict[str, object]:
    """行の値を決めるもの。規則だけが変わるとモデルの識別子は同じままなので、sourceも残す。"""
    from lisjong.deal_in.network import load_model

    root = Path(lisjong.__file__).parent
    return {
        "miai": {"bot": MIAI_BOT, "files": MIAI_FILES},
        "deal_in_model": load_model(model_path).identity,
        "sources": {
            **row_sources(),
            "learning": hash_files({name: root / name for name in LEARNING_SOURCES}),
        },
    }


def observer_seat(game: str) -> int:
    return hashlib.sha256(f"{SALT}:seat:{game}".encode()).digest()[0] % 4


def _one_game(task):
    from lisjong.records.mjai_events import MjaiReplayError

    game, raw, miai, folder = task
    started = time.monotonic()
    lines = gzip.decompress(raw).decode().splitlines()
    events = [json.loads(line) for line in lines if line.strip()]
    seat = observer_seat(game)
    try:
        for _ in recorded_discards(events):
            pass
    except MjaiReplayError as error:
        return error.reason.value
    answers = stored_answers(Path(folder), Path(miai), game, raw, seat, events)
    asked = time.monotonic()
    rows, counts = game_rows(events, seat, _MODEL, answers)
    counts["miai_seconds"] = round(asked - started, 2)
    counts["other_seconds"] = round(time.monotonic() - asked, 2)
    return rows, counts


def collect(options) -> None:
    started = time.monotonic()
    wanted = DAYS[options.use]
    if not wanted:
        raise SystemExit(f"STOP: the days of {options.use} are not fixed yet")
    check_miai(options.miai)
    fixed = {
        **versions(options.model),
        "collect_tool_sha256": sha256(Path(__file__)),
    }
    excluded = set(read_excluded(options.exclude))
    archives, days, hashes = {}, [], {}
    for path in options.zips:
        archive = zipfile.ZipFile(path)
        index = json.loads(archive.read("games.json"))
        games = [
            game["game_uuid"]
            for game in index["games"]
            if game["player_count"] == 4
            and game["game_uuid"] not in excluded
            and not any(
                p["is_disconnected"] or p["is_penalized"] for p in game["players"]
            )
        ]
        archives[index["date"]] = archive
        days.append((index["date"], games))
        hashes[index["date"]] = sha256(path)
    days.sort()
    if tuple(day for day, _ in days) != wanted:
        raise SystemExit(f"STOP: {options.use} needs exactly {wanted}")
    # 係数を決める対局と判定する対局は、日で分かれる。並びは正解を見ずに決まる。
    picked = [
        (day, game)
        for day, game in select_games(
            [(day, sorted(games)) for day, games in days],
            f"{SALT}:{options.use}",
            options.count,
        )
    ]
    options.answers.mkdir(exist_ok=True)
    options.out.mkdir()
    tasks = (
        (
            game,
            archives[day].read(f"logs/{game}.jsonl.gz"),
            str(options.miai),
            str(options.answers),
        )
        for day, game in picked
    )
    entries, failures = [], Counter()
    digest = hashlib.sha256()
    with (
        (options.out / "rows.f32").open("xb") as file,
        ProcessPoolExecutor(
            options.workers,
            initializer=_start_worker,
            initargs=(str(options.model),),
        ) as pool,
    ):
        results = pool.map(_one_game, tasks, buffersize=options.workers * 2)
        for (_, game), result in zip(picked, results, strict=True):
            if isinstance(result, str):
                failures[result] += 1
                if sum(failures.values()) > max(1, UNREADABLE_LIMIT * len(picked)):
                    raise SystemExit(f"STOP: unreadable games {dict(failures)}")
                continue
            rows, counts = result
            file.write(rows)
            digest.update(rows)
            entries.append({"id": game, "bytes": len(rows), **counts})
    write_json(
        options.out / "index.json",
        {
            "columns": list(COLUMNS),
            "use": options.use,
            "salt": SALT,
            "zips": hashes,
            **fixed,
            "rows_sha256": digest.hexdigest(),
            "unreadable": dict(failures),
            "seconds": round(time.monotonic() - started, 1),
            "games": entries,
        },
    )
    print(f"games={len(entries)} seconds={time.monotonic() - started:.0f}")


# ---- 合わせ方と採点 ----

FIXED = ("miai", "deal_in_model", "sources", "collect_tool_sha256")
"""係数を決めた行と判定する行で、同じでなければならない版。"""
METHODS = ("miai", "lisjong", "blend")
"""どれも係数を開発用の行で決める。1つだけの方も、定義の違いによる高さのずれを直して比べる。"""
FOLDS = 5
RIDGE = 1.0
"""件数の少ない区分で係数が暴れないための、弱い引き戻し（元の予測そのままへ）。"""


def _logit(values):
    return values.clamp(1e-7, 1 - 1e-7).logit()


def load_rows(path: Path):
    """(列名→値, 対局の番号, 記録)。"""
    import torch

    index = json.loads((path / "index.json").read_text(encoding="utf-8"))
    if index["columns"] != list(COLUMNS):
        raise SystemExit("STOP: the rows have other columns")
    data = (path / "rows.f32").read_bytes()
    if hashlib.sha256(data).hexdigest() != index["rows_sha256"]:
        raise SystemExit("STOP: the rows differ from their hash")
    table = torch.frombuffer(bytearray(data), dtype=torch.float32).view(
        -1, len(COLUMNS)
    )
    sizes = torch.tensor([g["bytes"] // (4 * len(COLUMNS)) for g in index["games"]])
    games = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    return {n: table[:, i].double() for i, n in enumerate(COLUMNS)}, games, index


def _inputs(rows, method: str):
    import torch

    parts = {"miai": ("miai",), "lisjong": ("lisjong",)}.get(
        method, ("miai", "lisjong")
    )
    return torch.stack([_logit(rows[name]) for name in parts], dim=1)


def fit_coefficients(rows, used) -> dict[str, list]:
    """区分ごとの係数（切片、Miai、lisjong）。ロンできるかの対数損失を小さくする。"""
    import torch

    result = {}
    for method in METHODS:
        x = _inputs(rows, method)
        prior = torch.tensor(
            [0.0] + [1.0 / x.shape[1]] * x.shape[1], dtype=torch.float64
        )
        cells = []
        for cell in range(len(CELLS)):
            chosen = used & (rows["cell"] == cell)
            if not chosen.any():
                cells.append(None)
                continue
            design = torch.cat([torch.ones(int(chosen.sum()), 1), x[chosen]], dim=1)
            y = rows["ron"][chosen]
            w = prior.clone()
            for _ in range(50):
                p = (design @ w).sigmoid()
                gradient = design.T @ (p - y) + RIDGE * (w - prior)
                hessian = (design.T * (p * (1 - p))) @ design + RIDGE * torch.eye(
                    len(w), dtype=torch.float64
                )
                step = torch.linalg.solve(hessian, gradient)
                w = w - step
                if step.abs().max() < 1e-9:
                    break
            else:
                raise FloatingPointError("the fit did not converge")
            cells.append(w.tolist())
        result[method] = cells
    return result


def predictions(rows, coefficients, method: str):
    import torch

    x = _inputs(rows, method)
    size = x.shape[1] + 1
    table = torch.tensor(
        [c or [math.nan] * size for c in coefficients[method]], dtype=torch.float64
    )[rows["cell"].long()]
    return (table[:, 0] + (table[:, 1:] * x).sum(1)).sigmoid()


def _loss(p, y):
    p = p.clamp(1e-7, 1 - 1e-7)
    return -(y * p.log() + (1 - y) * (-p).log1p())


def cross_predictions(rows, games, used) -> dict:
    """対局を5組に分け、その組を使わずに決めた係数で予測する。開発用データでの見込みに使う。"""
    import torch

    result = {m: torch.full_like(rows["ron"], math.nan) for m in METHODS}
    for fold in range(FOLDS):
        held = games % FOLDS == fold
        part = {name: values[held] for name, values in rows.items()}
        coefficients = fit_coefficients(rows, used & ~held)
        for method in METHODS:
            result[method][held] = predictions(part, coefficients, method)
    return result


def score(rows, games, game_count: int, predicted, *, samples=2000, seed=155_001):
    """区分×対局の損失の合計から、相対差と区間を出す。再抽出の単位は対局。"""
    import torch

    main = rows["kind"] == MAIN
    names = {
        "raw_miai": rows["miai"],
        "raw_lisjong": rows["lisjong"],
        **predicted,
    }
    key = games * len(CELLS) + rows["cell"].long()

    def total(values, used):
        out = torch.zeros(game_count * len(CELLS), dtype=torch.float64)
        return out.index_add_(0, key[used], values[used]).view(game_count, len(CELLS))

    generator = torch.Generator().manual_seed(seed)
    draws = torch.stack(
        [
            torch.bincount(
                torch.randint(game_count, (game_count,), generator=generator),
                minlength=game_count,
            )
            for _ in range(samples)
        ]
    ).double()
    result = {}
    for label, used in (("ron", main), ("ronned", main & (rows["thrown"] == 1))):
        losses = {n: total(_loss(p, rows[label]), used) for n, p in names.items()}
        number = total(torch.ones_like(rows["ron"]), used)
        hits = total(rows[label], used)
        cells = {}
        for index, cell in enumerate(CELLS):
            count = float(number[:, index].sum())
            if count == 0:
                continue
            cells[cell] = {
                "tiles": count,
                "hits": float(hits[:, index].sum()),
                **{n: float(v[:, index].sum()) / count for n, v in losses.items()},
                "ratio": float(total(names["blend"], used)[:, index].sum())
                / max(1.0, float(hits[:, index].sum())),
            }
        groups = {}
        for group, layers in GROUPS.items():
            members = [
                i
                for i, cell in enumerate(CELLS)
                if cell in cells and cell.split("/")[0] in layers
            ]
            entry = {}
            for base in ("miai", "lisjong"):

                def relative(weight, base=base, members=members):
                    """その種類の全区分の損失の合計を比べる。件数の少ない区分に左右されない。"""
                    a = (weight @ losses["blend"])[..., members].sum(-1)
                    b = (weight @ losses[base])[..., members].sum(-1)
                    return a / b - 1

                sampled = relative(draws).sort().values
                ends = (1 - CONFIDENCE) / 2
                entry[f"blend_vs_{base}"] = {
                    "difference": float(
                        relative(torch.ones(game_count, dtype=torch.float64))
                    ),
                    "interval": [
                        float(sampled[math.floor(ends * (samples - 1))]),
                        float(sampled[math.ceil((1 - ends) * (samples - 1))]),
                    ],
                    "standard_error": float(sampled.std()),
                }
            groups[group] = entry
        result[label] = {"cells": cells, "groups": groups}
    return result


SMALLEST = 0.005
"""意味があるとする最小の差: Miaiだけと比べた対数損失の減り0.5%。"""
CONFIDENCE = 1 - 0.05 / len(GROUPS)
"""3つの相手の種類を同時に見るので、区間を広げる（98.3%）。"""
WORST_RATIO = (0.90, 1.10)


def verdict(scored: dict, group: str) -> str:
    """`advance`（上乗せあり）、`no_effect`（あっても意味のある差に届かない）、`undecided`。"""
    main = scored["ron"]["groups"][group]["blend_vs_miai"]
    low, high = main["interval"]
    if low > -SMALLEST:
        return "no_effect"
    actual = scored["ronned"]["groups"][group]["blend_vs_miai"]["difference"]
    cells = [
        c
        for name, c in scored["ron"]["cells"].items()
        if name.split("/")[0] in GROUPS[group]
    ]
    hits = sum(c["hits"] for c in cells)
    ratio = sum(c["ratio"] * c["hits"] for c in cells) / max(hits, 1)
    if (
        high < 0
        and main["difference"] <= -SMALLEST
        and actual < 0
        and WORST_RATIO[0] <= ratio <= WORST_RATIO[1]
    ):
        return "advance"
    return "undecided"


def fit(options) -> None:
    rows, games, index = load_rows(options.rows)
    if index["use"] != "FIT":
        raise SystemExit("STOP: the coefficients use only FIT rows")
    main = rows["kind"] == MAIN
    # 見込みは交差検証で出す。固定する係数は、全部の行で決め直す。
    trial = score(
        rows, games, len(index["games"]), cross_predictions(rows, games, main)
    )
    trial["verdict"] = {group: verdict(trial, group) for group in GROUPS}
    frozen = {
        "schema": "miai-deal-in-blend-v1",
        "derived_from": "Miai Mahjong by nanomena",
        "coefficients": fit_coefficients(rows, main),
        "cells": list(CELLS),
        "smallest": SMALLEST,
        "confidence": CONFIDENCE,
        "rows_sha256": index["rows_sha256"],
        "game_ids": sorted(g["id"] for g in index["games"]),
        **{name: index[name] for name in FIXED},
        "tool_sha256": sha256(Path(__file__)),
        "trial": trial,
    }
    write_json(options.out, frozen)
    print(
        json.dumps(
            {"freeze_sha256": sha256(options.out), "verdict": trial["verdict"]},
        )
    )


def judge(options) -> None:
    if sha256(options.freeze) != options.freeze_sha256:
        raise SystemExit("STOP: the freeze file differs from the recorded hash")
    frozen = json.loads(options.freeze.read_text(encoding="utf-8"))
    rows, games, index = load_rows(options.rows)
    if index["use"] != "JUDGE":
        raise SystemExit("STOP: the judgement uses only JUDGE rows")
    if frozen["tool_sha256"] != sha256(Path(__file__)):
        raise SystemExit("STOP: this tool changed after the freeze")
    for name in FIXED:
        if frozen[name] != index[name]:
            raise SystemExit(f"STOP: {name} differs from the freeze")
    if {g["id"] for g in index["games"]} & set(frozen["game_ids"]):
        raise SystemExit("STOP: a game is used on both sides")
    # 印は、採点の前に、係数のfileの隣へ付ける。2回目は止まる。
    with options.freeze.with_suffix(".judged").open("x", encoding="utf-8") as mark:
        mark.write(index["rows_sha256"])
    predicted = {m: predictions(rows, frozen["coefficients"], m) for m in METHODS}
    scored = score(rows, games, len(index["games"]), predicted)
    scored["verdict"] = {group: verdict(scored, group) for group in GROUPS}
    write_json(options.out, scored)
    print(json.dumps(scored["verdict"]))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)

    def command(name, function, *paths):
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        for path in paths:
            sub.add_argument(f"--{path}", type=Path, required=True)
        return sub

    sub = command("collect", collect, "miai", "model", "exclude", "answers", "out")
    sub.add_argument("--use", choices=tuple(DAYS), required=True)
    sub.add_argument("--count", type=int, required=True)
    sub.add_argument("--workers", type=int, default=8)
    sub.add_argument("zips", type=Path, nargs="+")
    command("fit", fit, "rows", "out")
    sub = command("judge", judge, "rows", "freeze", "out")
    sub.add_argument("--freeze-sha256", required=True)
    options = parser.parse_args(arguments)
    options.function(options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
