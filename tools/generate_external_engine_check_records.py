"""外部の対局エンジンとの接続確認に使う、合成の対局を作るtool。

`lisjong-engine`の天鳳の設定（`TENHOU_RULES`）で、牌山をseedから作り、乱数で打つ4席に
半荘を打たせる。次の2つを1つのJSONに書く。

- `record`: 全席の手牌が見えるmjaiの牌譜。外部の解析エンジンへそのまま渡せる
- `decisions`: 各判断での`lisjong-engine`の合法手。外部エンジンの合法手と突き合わせる

実際の対局の牌譜、外部サービス、AIは使わない。打ち手は場面を増やすためのもので、強さに
意味はない。`lisjong-engine`はこのtoolだけが使い、`lisjong`の依存には加えない。

    PYTHONPATH=../lisjong-engine/src python tools/generate_external_engine_check_records.py

既定の出力は`tools/external_engine_check.json.gz`。同じseedからは同じ内容になる。既定のseedは、
槓（3種）・槍槓・ダブロン・九種九牌・四開槓が1回以上出て、判断が少ない組を240個から選んだ。
"""

import argparse
import gzip
import json
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from random import Random

from lisjong_engine.action_descriptor import (
    AnkanActionDescriptor,
    ChiActionDescriptor,
    DaiminkanActionDescriptor,
    DiscardActionDescriptor,
    KakanActionDescriptor,
    NineTerminalsActionDescriptor,
    PassActionDescriptor,
    PonActionDescriptor,
    RiichiActionDescriptor,
    RonActionDescriptor,
    TsumoActionDescriptor,
)
from lisjong_engine.driver import run_hanchan
from lisjong_engine.legal_actions import derive_riichi_declaration_discard_actions
from lisjong_engine.match_state import MatchState
from lisjong_engine.meld import Chi, Daiminkan, Kakan, Pon
from lisjong_engine.observation import ObservationDecisionKind
from lisjong_engine.riichi_event import RiichiDeclarationOutcome
from lisjong_engine.round_event import (
    DoraIndicatorRevealedEvent,
    KanDeclaredEvent,
    MeldCalledEvent,
    RiichiDeclaredEvent,
    RiichiFinalizedEvent,
    TileDiscardedEvent,
    TileDrawnEvent,
    TilesDealtEvent,
)
from lisjong_engine.round_result import (
    AbortiveDrawReason,
    AbortiveDrawResult,
    ExhaustiveDrawResult,
    WinResult,
)
from lisjong_engine.rule_presets import TENHOU_RULES
from lisjong_engine.seat import Seat
from lisjong_engine.win_context import RiichiStatus, WinMethod

FORMAT = "lisjong-external-engine-check-v1"
DEFAULT_SEEDS = (138, 191, 230)
DEFAULT_OUTPUT = Path(__file__).with_name("external_engine_check.json.gz")
DEPOSIT = 1000
HONORS = "ESWNPFC"
SEATS = tuple(Seat)
REASONS = {
    AbortiveDrawReason.NINE_TERMINALS: "kyushukyuhai",
    AbortiveDrawReason.FOUR_WINDS: "sufonrenta",
    AbortiveDrawReason.FOUR_KANS: "sukaikan",
    AbortiveDrawReason.FOUR_RIICHI: "suchareach",
    AbortiveDrawReason.TRIPLE_RON: "sanchaho",
}


def pai(tile) -> str:
    """`Tile`・`PublicTile`のmjai表記。"""
    kind = tile.tile_type.id
    if kind >= 27:
        return HONORS[kind - 27]
    return f"{kind % 9 + 1}{'mps'[kind // 9]}{'r' if tile.is_red else ''}"


def plain(tile) -> str:
    return pai(tile).removesuffix("r")


def _discard_token(tile, tsumogiri: bool, riichi: bool) -> str:
    return f"{'riichi-' if riichi else ''}{pai(tile)}{'*' if tsumogiri else ''}"


def token(action) -> str:
    """合法手の表記。`*`はツモ切り、鳴きは手から出す牌を書く。"""
    match action:
        case DiscardActionDescriptor():
            return _discard_token(action.tile, action.is_tsumogiri, riichi=False)
        case ChiActionDescriptor():
            return "-".join(["chi", *sorted(map(pai, action.consumed_tiles))])
        case PonActionDescriptor():
            return "-".join(["pon", *sorted(map(pai, action.consumed_tiles))])
        case DaiminkanActionDescriptor():
            return f"daiminkan-{plain(action.tile)}"
        case AnkanActionDescriptor():
            return f"ankan-{plain(action.tiles[0])}"
        case KakanActionDescriptor():
            return f"kakan-{plain(action.tile)}"
        case TsumoActionDescriptor():
            return "tsumo"
        case RonActionDescriptor():
            return "ron"
        case PassActionDescriptor():
            return "pass"
        case NineTerminalsActionDescriptor():
            return "kyushu"
    raise ValueError(f"unsupported action: {action!r}")


@lru_cache(maxsize=None)
def _suit_blocks(counts: tuple[int, ...], honors: bool) -> frozenset[tuple[int, int]]:
    """1色から取れる(面子, 搭子)の数の組。"""
    first = next((rank for rank, count in enumerate(counts) if count), None)
    if first is None:
        return frozenset({(0, 0)})
    found = set()

    def take(offsets: tuple[int, ...], meld: int, partial: int) -> None:
        left = list(counts)
        for offset in offsets:
            if first + offset >= len(left) or left[first + offset] == 0:
                return
            left[first + offset] -= 1
        for melds, partials in _suit_blocks(tuple(left), honors):
            found.add((melds + meld, partials + partial))

    take((0,), 0, 0)
    take((0, 0), 0, 1)
    take((0, 0, 0), 1, 0)
    if not honors:
        take((0, 1), 0, 1)
        take((0, 2), 0, 1)
        take((0, 1, 2), 1, 0)
    return frozenset(found)


@lru_cache(maxsize=None)
def shanten(counts: tuple[int, ...], melds: int) -> int:
    """打牌を選ぶためだけの向聴数（通常形と七対子）。"""
    best = 8
    for pair in (None, *(kind for kind in range(34) if counts[kind] >= 2)):
        left = list(counts)
        if pair is not None:
            left[pair] -= 2
        blocks = {(melds, 0)}
        for start, end in ((0, 9), (9, 18), (18, 27), (27, 34)):
            suit = _suit_blocks(tuple(left[start:end]), start == 27)
            blocks = {(a + c, b + d) for a, b in blocks for c, d in suit}
        for made, partial in blocks:
            usable = min(partial, 4 - made) if made <= 4 else 0
            best = min(best, 8 - 2 * made - usable - (pair is not None))
    if melds == 0:
        pairs = sum(count >= 2 for count in counts)
        kinds = sum(count >= 1 for count in counts)
        best = min(best, 6 - pairs + max(0, 7 - kinds))
    return best


def _counts(tiles: Sequence) -> list[int]:
    counts = [0] * 34
    for tile in tiles:
        counts[tile.tile_type.id] += 1
    return counts


class SyntheticPlayer:
    """場面を増やすための打ち手。向聴数を減らしながら、乱数で鳴き・立直・槓をする。"""

    def __init__(self, random: Random) -> None:
        self._random = random

    def choose(self, observation, options):
        by_type: dict[type, list] = {}
        for option in options:
            by_type.setdefault(type(option), []).append(option)
        chance = self._random.random
        if TsumoActionDescriptor in by_type and chance() < 0.95:
            return by_type[TsumoActionDescriptor][0]
        if RonActionDescriptor in by_type and chance() < 0.9:
            return by_type[RonActionDescriptor][0]
        if NineTerminalsActionDescriptor in by_type and chance() < 0.5:
            return by_type[NineTerminalsActionDescriptor][0]
        if RiichiActionDescriptor in by_type and chance() < 0.85:
            return by_type[RiichiActionDescriptor][0]
        for kind, rate in (
            (AnkanActionDescriptor, 0.9),
            (KakanActionDescriptor, 0.9),
            (DaiminkanActionDescriptor, 0.3),
        ):
            if kind in by_type and chance() < rate:
                return self._random.choice(by_type[kind])
        if PassActionDescriptor in by_type:
            calls = by_type.get(PonActionDescriptor, []) + by_type.get(
                ChiActionDescriptor, []
            )
            if calls and chance() < 0.35:
                return self._random.choice(calls)
            return by_type[PassActionDescriptor][0]
        return self._discard(observation, by_type[DiscardActionDescriptor])

    def _discard(self, observation, options):
        counts = _counts(observation.hand_tiles)
        melds = sum(
            len(item.melds)
            for item in observation.melds
            if item.seat is observation.viewer_seat
        )

        def cost(option) -> tuple[int, float]:
            left = counts.copy()
            left[option.tile.tile_type.id] -= 1
            return shanten(tuple(left), melds), self._random.random()

        return min(options, key=cost)


class HanchanWriter:
    """1半荘を打たせ、牌譜と判断ごとの合法手を集める。"""

    def __init__(self, seed: int) -> None:
        self.state = MatchState(seed=seed, rules=TENHOU_RULES)
        self.lines: list[dict] = [
            {"type": "start_game", "names": [f"synthetic-{i}" for i in range(4)]}
        ]
        self.decisions: list[list] = []
        self.coverage: Counter[str] = Counter()
        self._player = SyntheticPlayer(Random(f"external-engine-check:{seed}"))
        self._round = -1
        self._cursor = 0
        self._moves = 0
        self._accepted = [False] * 4
        self._riichi: list | None = None

    def run(self) -> dict:
        finished = run_hanchan(
            self.state,
            {seat: self._select for seat in SEATS},
            on_transaction_observation=lambda _: self._drain(),
            on_round_evidence_complete=lambda _: self._drain(),
        )
        self._settle()
        scores = [finished.final_raw_scores[seat] for seat in SEATS]
        self.lines.append({"type": "end_game", "scores": scores})
        return {
            "seed": self.state.match_seed,
            "record": self.lines,
            "decisions": self.decisions,
        }

    def _begin_round(self) -> None:
        position = self.state.position
        self._settle()
        self._round += 1
        self._cursor = 0
        self._moves = 0
        self._accepted = [False] * 4
        self.lines.append(
            {
                "type": "start_kyoku",
                "bakaze": "ESWN"[
                    ("EAST", "SOUTH", "WEST", "NORTH").index(
                        position.prevailing_wind.name
                    )
                ],
                "kyoku": position.hand_number,
                "honba": position.honba,
                "kyotaku": position.riichi_sticks,
                "oya": SEATS.index(position.dealer_seat),
                "scores": [self.state.scores[seat] for seat in SEATS],
                "dora_marker": pai(self.state.active_round.revealed_dora_indicators[0]),
                "tehais": [[] for _ in SEATS],
            }
        )

    def _drain(self) -> None:
        """前回から後に起きたengineのeventを牌譜に書く。"""
        active = self.state.active_round
        if self._round < len(self.state.history):
            self._begin_round()
        events = active.events.events
        for event in events[self._cursor :]:
            self._write(event)
        self._cursor = len(events)

    def _write(self, event) -> None:
        match event:
            case TilesDealtEvent():
                start = next(
                    line
                    for line in reversed(self.lines)
                    if line["type"] == "start_kyoku"
                )
                start["tehais"][SEATS.index(event.seat)] += map(pai, event.tiles)
            case TileDrawnEvent():
                self._move("tsumo", event.seat, pai=pai(event.tile))
            case RiichiDeclaredEvent():
                # 宣言牌のdahaiより後に届くので、その前へ入れる。
                actor = SEATS.index(event.declaration.seat)
                self.lines.insert(
                    self._last_discard(), {"type": "reach", "actor": actor}
                )
                self.coverage["reach"] += 1
            case TileDiscardedEvent():
                self._move(
                    "dahai",
                    event.seat,
                    pai=pai(event.tile),
                    tsumogiri=event.is_tsumogiri,
                )
            case RiichiFinalizedEvent():
                done = event.finalization
                if done.outcome is RiichiDeclarationOutcome.ESTABLISHED:
                    actor = SEATS.index(done.declaration.seat)
                    self._accepted[actor] = True
                    self.lines.append({"type": "reach_accepted", "actor": actor})
            case MeldCalledEvent():
                self._call(event.seat, event.meld)
            case KanDeclaredEvent():
                self._kan(event.seat, event.kan)
            case DoraIndicatorRevealedEvent():
                self.lines.append({"type": "dora", "dora_marker": pai(event.indicator)})
                self.coverage["dora"] += 1

    def _last_discard(self) -> int:
        return max(i for i, line in enumerate(self.lines) if line["type"] == "dahai")

    def _move(self, kind: str, seat: Seat, **fields) -> None:
        self.lines.append({"type": kind, "actor": SEATS.index(seat), **fields})
        self.coverage[kind] += 1
        self._moves += 1

    def _call(self, seat: Seat, meld) -> None:
        kind = {Chi: "chi", Pon: "pon", Daiminkan: "daiminkan"}[type(meld)]
        self._move(
            kind,
            seat,
            target=SEATS.index(meld.source_seat),
            pai=pai(meld.called_tile),
            consumed=[pai(tile) for tile in meld.consumed_tiles],
        )

    def _kan(self, seat: Seat, kan) -> None:
        if isinstance(kan, Kakan):
            used = (kan.pon.called_tile, *kan.pon.consumed_tiles)
            self._move(
                "kakan",
                seat,
                pai=pai(kan.added_tile),
                consumed=[pai(tile) for tile in used],
            )
        else:
            self._move("ankan", seat, consumed=[pai(tile) for tile in kan.tiles])

    def _settle(self) -> None:
        """直前に終わった局の結果を書く。"""
        if self._round < 0:
            return
        done = self.state.history[self._round]
        start = next(
            line for line in reversed(self.lines) if line["type"] == "start_kyoku"
        )
        # mjaiのdeltasは、この局の立直棒を出す前の点との差にする。
        deltas = [
            done.scores_after_settlement[seat]
            - start["scores"][index]
            + DEPOSIT * self._accepted[index]
            for index, seat in enumerate(SEATS)
        ]
        match done.result:
            case WinResult() as win:
                self._win(win, deltas)
            case ExhaustiveDrawResult() as drawn:
                self.coverage["fanpai"] += 1
                self.coverage["nagashimangan"] += len(drawn.nagashi_mangan_seats)
                self.lines.append(
                    {
                        "type": "ryukyoku",
                        "reason": "fanpai",
                        "tenpais": [seat in drawn.tenpai_seats for seat in SEATS],
                        "deltas": deltas,
                    }
                )
            case AbortiveDrawResult() as aborted:
                reason = REASONS[aborted.reason]
                self.coverage[reason] += 1
                self.lines.append(
                    {"type": "ryukyoku", "reason": reason, "deltas": deltas}
                )
        self.lines.append({"type": "end_kyoku"})

    def _win(self, win: WinResult, deltas: list[int]) -> None:
        tsumo = win.method is WinMethod.TSUMO
        self.coverage["hora-tsumo" if tsumo else "hora-ron"] += 1
        self.coverage["double-ron"] += len(win.winners) == 2
        self.coverage["chankan"] += win.origin.name == "KAKAN"
        ura = [
            pai(tile)
            for tile in (*win.dora_indicators.ura, *win.dora_indicators.kan_ura)
        ]
        for index, winner in enumerate(win.winners):
            actor = SEATS.index(winner.seat)
            riichi = winner.context.riichi_status is not RiichiStatus.NONE
            line = {
                "type": "hora",
                "actor": actor,
                "target": actor if tsumo else SEATS.index(win.source_seat),
                "pai": pai(win.winning_tile),
                # 合計だけが意味を持つので、ダブロンでは最初の和了にまとめる。
                "deltas": deltas if index == 0 else [0] * 4,
            }
            if riichi:
                line["uradora_markers"] = ura
            self.lines.append(line)

    def _select(self, observation, options):
        self._drain()
        seat = observation.viewer_seat
        chosen = self._player.choose(observation, options)
        if observation.decision_kind is ObservationDecisionKind.RIICHI_DISCARD:
            # 立直の宣言と宣言牌は、外部エンジンでは1つの手になる。
            row = self._riichi
            row[4] = _discard_token(chosen.tile, chosen.is_tsumogiri, riichi=True)
            self._riichi = None
            return chosen
        legal = {token(item) for item in options if not _declares_riichi(item)}
        if any(map(_declares_riichi, options)):
            legal |= self._riichi_discards(seat)
        for item in legal:
            self.coverage[f"legal-{item.split('-')[0]}"] += "-" in item
        row = [self._round, self._moves, SEATS.index(seat), sorted(legal), None]
        if _declares_riichi(chosen):
            self._riichi = row
        else:
            row[4] = token(chosen)
        if legal != {"pass"}:
            self.decisions.append(row)
        return chosen

    def _riichi_discards(self, seat: Seat) -> set[str]:
        active = self.state.active_round
        tiles = {tile.id: tile for tile in active.hand_tiles(seat)}
        return {
            _discard_token(
                tiles[action.tile_id],
                action.tile_id == active.drawn_tile_id,
                riichi=True,
            )
            for action in derive_riichi_declaration_discard_actions(
                active._committed_view(), seat
            )
        }


def _declares_riichi(action) -> bool:
    return isinstance(action, RiichiActionDescriptor)


def build(seeds: Sequence[int]) -> tuple[dict, Counter[str]]:
    coverage: Counter[str] = Counter()
    games = []
    for seed in seeds:
        writer = HanchanWriter(seed)
        games.append(writer.run())
        coverage += writer.coverage
    return {
        "format": FORMAT,
        "rules": f"{TENHOU_RULES.name}/{TENHOU_RULES.version}",
        "games": games,
    }, coverage


def render(document: dict) -> str:
    """差分が読めるように、牌譜のeventと判断を1行ずつ書く。"""

    def compact(value) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    games = []
    for game in document["games"]:
        rows = {
            name: ",\n".join(map(compact, game[name]))
            for name in ("record", "decisions")
        }
        games.append(
            f'{{"seed":{game["seed"]},\n"record":[\n{rows["record"]}\n],\n'
            f'"decisions":[\n{rows["decisions"]}\n]}}'
        )
    head = (
        f'{{"format":{compact(document["format"])},"rules":{compact(document["rules"])}'
    )
    return f"{head},\n" + '"games":[\n' + ",\n".join(games) + "\n]}\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args(argv)
    document, coverage = build(arguments.seeds or DEFAULT_SEEDS)
    text = render(document).encode()
    arguments.output.write_bytes(gzip.compress(text, mtime=0))
    count = sum(len(game["decisions"]) for game in document["games"])
    print(f"{arguments.output}: {len(document['games'])} games, {count} decisions")
    print(dict(sorted(coverage.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
