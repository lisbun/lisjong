"""放銃率の推定（lisbun/lisjong#421）に使える件数を、手元の牌譜で層別に数える。

`python tools/count_deal_in_data.py <*.jsonl.gz のfolder> --output counts.json`

牌譜は読むだけで、通信も学習もしない。出力は合計だけで、対局ID・名前・手牌を含めない。
1件は「ある打牌の判断での、相手1人」。同じ局の連続する局面は互いに似ているため、
独立した件数の目安として、局と対局の数も並べる。

出力のうち`opening_unchanged`は、予測を0%とするため学習と精度評価から除く局面
（相手が局の最初から全てツモ切り、または未打牌）で、`layers`には含めない。
"""

import argparse
import gzip
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lisjong.deal_in.estimate import DealInShape
from lisjong.deal_in.rules import opening_hand_unchanged
from lisjong.deal_in.truth import DealInTruth, deal_in_truth
from lisjong.policy_contract import MeldKind, PolicyInput, RiichiState, Seat, Tile
from lisjong.records.discards import RecordedDiscard, recorded_discards
from lisjong.records.mjai_events import MjaiReplayError

SCHEMA = "deal-in-data-counts-v1"
_UNREADABLE = "unreadable"


def layer(policy_input: PolicyInput, opponent: Seat) -> str:
    player = policy_input.players[int(opponent)]
    if player.riichi is not RiichiState.NONE:
        return "riichi"
    calls = sum(meld.kind is not MeldKind.ANKAN for meld in player.melds)
    return "dama" if calls == 0 else f"open{min(calls, 3)}"


def turn_band(policy_input: PolicyInput) -> str:
    turn = len(policy_input.players[int(policy_input.self_seat)].discards) + 1
    return "01-06" if turn <= 6 else "07-12" if turn <= 12 else "13-"


def _quantities(truth: DealInTruth, hand: frozenset[Tile]) -> Counter[str]:
    winning = [row for row in truth.rows if row.available and row.shape is not None]
    in_hand = [row for row in winning if row.tile in hand]
    return Counter(
        {
            "decisions": 1,
            "tenpai": int(truth.tenpai),
            "tenpai_furiten": int(truth.furiten),
            "can_ron": int(bool(winning)),
            # 赤5と通常5は別の行だが、ここでは1つの牌種として数える。
            "ron_tile_types": len({row.tile.tile_type for row in winning}),
            "can_ron_from_hand": int(bool(in_hand)),
            "ron_tile_types_in_hand": len({row.tile.tile_type for row in in_hand}),
            **{
                f"shape_{shape.name.lower()}": len(
                    {row.tile.tile_type for row in winning if row.shape is shape}
                )
                for shape in DealInShape
            },
        }
    )


def count_game(discards: list[RecordedDiscard]) -> dict[str, Counter[str]]:
    """1対局の件数。keyは`層/巡目`、層全体は`層/all`。"""
    counts: dict[str, Counter[str]] = {}
    seen: set[tuple] = set()

    def add(key: str, quantities: Counter[str], round_key: tuple) -> None:
        total = counts.setdefault(key, Counter())
        total.update(quantities)
        for name in ("decisions", "tenpai", "can_ron", "can_ron_from_hand"):
            if not quantities[name]:
                continue
            for unit, identity in (("rounds", round_key), ("games", ())):
                mark = (key, name, unit, identity)
                if mark not in seen:
                    seen.add(mark)
                    total[f"{name}_{unit}"] += 1

    for discard in discards:
        public = discard.policy_input
        hand = frozenset(public.own_hand.concealed_tiles)
        for state, activity in zip(
            discard.full_states, discard.activities, strict=True
        ):
            opponent = state.opponent
            quantities = _quantities(deal_in_truth(state), hand)
            # 「局」は、局と相手の組で数える。
            round_key = (discard.round_index, opponent)
            if opening_hand_unchanged(public, opponent, activity):
                streak = activity.opportunities
                add(f"opening_unchanged/{streak:02d}", quantities, round_key)
                add("opening_unchanged/all", quantities, round_key)
                continue
            name = layer(public, opponent)
            add(f"{name}/{turn_band(public)}", quantities, round_key)
            add(f"{name}/all", quantities, round_key)
    return counts


def count_file(path: Path) -> tuple[str | None, dict[str, Counter[str]], int]:
    """(失敗の理由, 件数, 打牌数)。途中で止まった対局は、読めた分も使わない。"""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            events = [json.loads(line) for line in file if line.strip()]
        discards = list(recorded_discards(events))
    except MjaiReplayError as error:
        return error.reason.value, {}, 0
    except OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError:
        return _UNREADABLE, {}, 0
    try:
        return None, count_game(discards), len(discards)
    except ValueError as error:
        # 正解作成が矛盾を見つけた対局。理由はコード側の固定文だけで、牌譜の中身を含まない。
        return f"truth: {error}", {}, 0


def summarize(results) -> dict:
    failures: Counter[str] = Counter()
    groups: dict[str, Counter[str]] = {}
    games = discards = 0
    for failure, counts, count in results:
        if failure is not None:
            failures[failure] += 1
            continue
        games += 1
        discards += count
        for key, values in counts.items():
            groups.setdefault(key, Counter()).update(values)
    opening = {k: dict(v) for k, v in sorted(groups.items()) if k.startswith("opening")}
    return {
        "schema": SCHEMA,
        "games": games,
        "failed_games": dict(sorted(failures.items())),
        "discards": discards,
        "layers": {
            key: dict(values)
            for key, values in sorted(groups.items())
            if key not in opening
        },
        "opening_unchanged": opening,
    }


def _table(summary: dict) -> str:
    names = (
        "decisions",
        "tenpai",
        "tenpai_rounds",
        "can_ron",
        "can_ron_rounds",
        "can_ron_games",
        "ron_tile_types_in_hand",
    )
    lines = [f"games={summary['games']} discards={summary['discards']}"]
    lines.append(f"failed={summary['failed_games']}")
    lines.append("".join(["group".ljust(24), *(name.rjust(24) for name in names)]))
    for section in ("layers", "opening_unchanged"):
        for key, values in summary[section].items():
            cells = (str(values.get(name, 0)).rjust(24) for name in names)
            lines.append("".join([key.ljust(24), *cells]))
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2)
    )
    options = parser.parse_args(arguments)
    paths = sorted(options.folder.glob("*.jsonl.gz"))
    if not paths:
        parser.error("no *.jsonl.gz in the folder")
    if options.output.exists():
        parser.error("the output already exists")
    with ProcessPoolExecutor(options.workers) as executor:
        summary = summarize(executor.map(count_file, paths))
    with options.output.open("x", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(_table(summary))
    return 0 if not summary["failed_games"] else 1


if __name__ == "__main__":
    sys.exit(main())
