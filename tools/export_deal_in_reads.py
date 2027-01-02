"""牌譜の局面ごとに、放銃率の読みと正解を、別々のfileへ書き出す（lisbun/lisjong#440）。

別の先読みが、相手の手牌の配り方に読みを使えるようにするためのtool。1行に1件のJSONで、
次の3つを作る。

- `positions.jsonl.gz`: 局面。局の始めから判断までの、判断する席から見えるMJAIの記録
- `reads.jsonl.gz`: 局面と相手の組ごとの読み。公開情報だけから計算する
- `answers.jsonl.gz`: 同じ組の正解。採点だけに使い、ほかの2つと混ぜない

局面は「全対局の1つ目、全対局の2つ目、…」の順に並べる。先頭から何件で切っても、対局に
偏らない標本になる。対局IDは書かず、通し番号に置き換える。

通信はしない。牌譜・重み・書き出したfileはGitに入れない。Linuxと`ml` extraが必要。
"""

import argparse
import gzip
import hashlib
import json
import time
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from deal_in_rows import read_excluded, row_sources, select_games, sha256, write_json

from lisjong.belief.canonical_axes import tile_type_index
from lisjong.deal_in.estimate import (
    DEAL_IN_TILES,
    CandidateKind,
    DealInCandidate,
    DealInStatus,
)
from lisjong.deal_in.features import discardable_tiles
from lisjong.deal_in.provision import provided_deal_in
from lisjong.deal_in.truth import deal_in_truth
from lisjong.policy_contract.riichi import RiichiState
from lisjong.records.discards import recorded_discards
from lisjong.records.mjai_events import MjaiReplayError

SALT = "lisjong-440-reads-v1"
UNREADABLE_LIMIT = 0.001
FILES = ("positions", "reads", "answers")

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
}
"""書き出す項目。ここにない種類の記録は、中身を確かめていないので止める。"""
_OPENERS = ("tsumo", "chi", "pon")
_CANDIDATES = tuple(
    DealInCandidate(CandidateKind.DISCARD, tile) for tile in DEAL_IN_TILES
)


def visible_to(event: dict, seat: int) -> dict:
    """`seat`から見える項目だけを残す。相手の配牌とツモは`?`にする。"""
    kind = event["type"]
    out = {key: event[key] for key in _FIELDS[kind].split() if key in event}
    if kind == "start_kyoku":
        out["tehais"] = [
            hand if index == seat else ["?"] * len(hand)
            for index, hand in enumerate(event["tehais"])
        ]
    if kind == "tsumo" and event["actor"] != seat:
        out["pai"] = "?"
    return {"type": kind, **out}


def seen_before(events: list[dict], index: int, seat: int) -> list[dict]:
    """局の始めから、`index`の打牌を選ぶ直前のツモか鳴きまでの記録。

    その後に公開されたドラは、打牌を選ぶ時には見えていないので入れない。
    """
    end = index - 1
    while events[end]["type"] not in _OPENERS:
        if events[end]["type"] != "dora":
            raise ValueError("a discard does not follow a draw or a call")
        end -= 1
    if events[end]["actor"] != seat:
        raise ValueError("the draw or call belongs to another seat")
    start = end
    while events[start]["type"] != "start_kyoku":
        start -= 1
    return [visible_to(event, seat) for event in events[start : end + 1]]


def _short(value: float) -> float:
    return float(f"{value:.6g}")


def read_of(model, public, opponent, activity) -> dict:
    """相手1人の読み。公開情報だけを受け取る。

    `shape`と`band`は聴牌率を掛けた後の確率。`parts`が偽なら、内訳は精度の基準に届いて
    いないので、合計の放銃率と聴牌率だけを使う。
    """
    result = provided_deal_in(
        model, public, opponent, activity, _CANDIDATES, decision_id="export"
    )
    provided = result.status is DealInStatus.PROVIDED
    asleep = provided and result.model_identity is None
    shape = [[0.0] * 5 for _ in range(34)]
    band, known, zero = [], [], set()
    for row in result.candidates:
        index = tile_type_index(row.candidate.tile.tile_type)
        values = row.probabilities
        known.append(values is not None)
        band.append([0.0] * 7 if values is None else [_short(v) for v in values.bands])
        if values is not None:
            shape[index] = [_short(v) for v in values.shapes]
        if row.zero_reason is not None and row.zero_reason.is_certain:
            zero.add(index)
    return {
        "opp": int(opponent),
        "status": result.status.value,
        "parts": result.breakdown_provided,
        "asleep": asleep,
        "ready": _short(result.tenpai) if provided else None,
        "shape": shape if provided else None,
        "band": band if provided else None,
        "known": known,
        "zero": sorted(zero),
        "model": result.model_identity,
    }


def answer_of(state, playable: set[int], zero: list[int]) -> dict:
    """相手1人の正解。`playable`は切れる牌種、`zero`は読みが確実な0とした牌種。"""
    truth = deal_in_truth(state)
    shapes = {
        tile_type_index(row.tile.tile_type): int(row.shape)
        for row in truth.rows
        if row.shape is not None
    }
    if shapes.keys() & set(zero):
        raise ValueError("a certain zero tile can be ronned")
    return {
        "opp": int(state.opponent),
        "ron": sorted(shapes),
        "shapes": [shapes[tile] for tile in sorted(shapes)],
        "ready": truth.tenpai,
        "use": sorted(playable - set(zero)),
        "zero": zero,
    }


def chosen_discards(events: list[dict], game: str, count: int) -> tuple[list, Counter]:
    """自分で牌を選べる打牌から、正解を見ずに`count`個を選ぶ。

    立直後のツモ切りと、立直の宣言牌は除く。宣言牌は、宣言した後の状態で記録されていて、
    打牌だけを選ぶ局面とは違うため。
    """
    found, counts = [], Counter()
    for discard in recorded_discards(events):
        riichi = discard.policy_input.players[
            int(discard.policy_input.self_seat)
        ].riichi
        if riichi is not RiichiState.NONE:
            counts[f"own_riichi_{riichi.name.lower()}"] += 1
            continue
        key = f"{SALT}:decision:{game}:{discard.event_index}".encode()
        found.append((hashlib.sha256(key).digest(), discard))
    counts["decisions"] = len(found)
    found.sort(key=lambda item: item[0])
    return [discard for _, discard in found[:count]], counts


def game_parts(events: list[dict], game: str, count: int, model):
    """1対局の、選んだ局面ごとの(局面, 読み3人分, 正解3人分)と件数。"""
    discards, counts = chosen_discards(events, game, count)
    parts = []
    for discard in discards:
        public = discard.policy_input
        seat = int(public.self_seat)
        playable = {tile_type_index(t.tile_type) for t in discardable_tiles(public)}
        position = {
            "me": seat,
            "ev": seen_before(events, discard.event_index, seat),
        }
        opponents = [s.opponent for s in discard.full_states]
        reads = [
            read_of(model, public, opponent, activity)
            for opponent, activity in zip(opponents, discard.activities, strict=True)
        ]
        answers = [
            answer_of(state, playable, read["zero"])
            for state, read in zip(discard.full_states, reads, strict=True)
        ]
        for read in reads:
            counts[f"status_{read['status']}"] += 1
            counts["asleep"] += read["asleep"]
            counts["without_parts"] += (
                read["status"] == "provided" and not read["parts"]
            )
        parts.append((position, reads, answers))
    return parts, counts


_MODEL = None


def _start_worker(model_path: str) -> None:
    global _MODEL
    import torch

    from lisjong.deal_in.network import load_model

    torch.set_num_threads(1)
    _MODEL = load_model(Path(model_path))


def _lines(rows: list[dict]) -> bytes:
    """gzipの1区切り。つなげたfileも、そのまま1つのgzipとして読める。"""
    text = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    return gzip.compress(text.encode(), mtime=0)


def _one_game(task):
    game, name, raw, count = task
    lines = gzip.decompress(raw).decode().splitlines()
    events = [json.loads(line) for line in lines if line.strip()]
    try:
        parts, counts = game_parts(events, game, count, _MODEL)
    except MjaiReplayError as error:
        return error.reason.value
    packed = []
    for rank, (position, reads, answers) in enumerate(parts):
        key = {"id": f"{name}-{rank}"}
        packed.append(
            (
                _lines([{**key, "game": name, **position}]),
                _lines([{**key, **read} for read in reads]),
                _lines([{**key, **answer} for answer in answers]),
            )
        )
    return packed, counts


def eligible_games(archive: zipfile.ZipFile) -> tuple[str, list[str]]:
    index = json.loads(archive.read("games.json"))
    return index["date"], sorted(
        str(uuid.UUID(game["game_uuid"]))
        for game in index["games"]
        if game["player_count"] == 4
        and not any(p["is_disconnected"] or p["is_penalized"] for p in game["players"])
    )


def export(options) -> None:
    from lisjong.deal_in.network import load_model

    started = time.monotonic()
    archive = zipfile.ZipFile(options.zip)
    day, games = eligible_games(archive)
    if day != options.day:
        raise SystemExit(f"STOP: the archive is for {day}")
    excluded = set(read_excluded(options.exclude))
    left = [game for game in games if game not in excluded]
    picked = select_games([(day, left)], SALT, options.games)
    prefix = day[5:].replace("-", "")
    tasks = (
        (
            game,
            f"{prefix}-{number:04d}",
            archive.read(f"logs/{game}.jsonl.gz"),
            options.positions,
        )
        for number, (_, game) in enumerate(picked)
    )
    options.out.mkdir()
    counts, failures, packed = Counter(), Counter(), []
    with ProcessPoolExecutor(
        options.workers, initializer=_start_worker, initargs=(str(options.model),)
    ) as pool:
        for result in pool.map(_one_game, tasks, buffersize=options.workers * 4):
            if time.monotonic() - started > options.minutes * 60:
                raise SystemExit("STOP: the time limit was exceeded")
            if isinstance(result, str):
                failures[result] += 1
                if sum(failures.values()) > max(1, UNREADABLE_LIMIT * len(picked)):
                    raise SystemExit(f"STOP: unreadable games {dict(failures)}")
                continue
            packed.append(result[0])
            counts.update(result[1])
    written = 0
    for column, name in enumerate(FILES):
        written = 0
        with (options.out / f"{name}.jsonl.gz").open("xb") as file:
            for rank in range(options.positions):
                for game in packed:
                    if rank < len(game):
                        file.write(game[rank][column])
                        written += 1
    summary = {
        "day": day,
        "salt": SALT,
        "eligible_games": len(games),
        "excluded_games": len(games) - len(left),
        "games": len(packed),
        "positions": written,
        "positions_per_game": options.positions,
        "unreadable": dict(failures),
        "counts": dict(sorted(counts.items())),
        "model": load_model(options.model).identity,
        "commit": options.commit,
        "tool_sha256": sha256(Path(__file__)),
        "sources": row_sources(),
        "zip_sha256": sha256(options.zip),
        "files_sha256": {
            name: sha256(options.out / f"{name}.jsonl.gz") for name in FILES
        },
        "seconds": round(time.monotonic() - started, 1),
    }
    write_json(options.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip", type=Path, help="取得済みの日次ZIP")
    parser.add_argument("--day", required=True, help="ZIPの日付（確認用）")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="lisjongのcommit（記録用）")
    parser.add_argument("--exclude", type=Path, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--positions", type=int, required=True, help="1対局の局面数")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--minutes", type=float, default=120)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args())


if __name__ == "__main__":
    main()
