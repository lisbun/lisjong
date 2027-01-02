"""牌譜から、学習・採点用の行を作る。相手の実手牌（`truth`）を使うので推論へ渡さない。

1行は「ある打牌の判断での、相手1人」。`ROW_COLUMNS`の順に並べた固定長のbyte列で、
先頭が`features.encode`の入力、残りが正解と採点用の印。ロンできる牌の待ち形と点数帯は
別の表（`RON_ROW`）にし、行番号で結び付ける。
"""

import hashlib
import json
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from lisjong.belief.canonical_axes import tile_type_index
from lisjong.deal_in.estimate import BAND_COUNT, DEAL_IN_TILES
from lisjong.deal_in.features import (
    FEATURE_COUNT,
    FEATURE_DEFINITION,
    TILE_TYPES,
    discardable_tiles,
    encode,
    layer_index,
    shape_masks,
    tile_classes,
    turn_band_index,
)
from lisjong.deal_in.rules import certain_ron_illegal_tile_types, opening_hand_unchanged
from lisjong.deal_in.truth import deal_in_truth
from lisjong.records.discards import recorded_discards

ROW_DEFINITION = "deal-in-rows-v3"
EXCLUDED = 255
"""規則（残り枚数と振聴）で確実に0、または存在し得ない牌。学習からも採点からも除く。"""

_WIDTHS = (
    ("features", FEATURE_COUNT),
    ("round", 1),
    ("opponent", 1),
    ("layer", 1),
    ("turn_band", 1),
    ("dealer", 1),  # 相手が親か
    ("tenpai", 1),
    ("label", 34),  # 0=ロン不可、1〜5=待ち形、255=除く
    ("possible", 34),  # ロンされ得る待ち形のbit
    ("discardable", 34),  # 実際に切れて、確実な0でない牌種
    ("tile_class", 34),
    ("discardable37", 37),  # 同じ条件の、赤5を分けた行
)


def _columns() -> tuple[dict[str, tuple[int, int]], int]:
    columns, offset = {}, 0
    for name, width in _WIDTHS:
        columns[name] = (offset, offset + width)
        offset += width
    return columns, offset


ROW_COLUMNS, ROW_WIDTH = _columns()

RON_FIELDS = 2 + 2 * BAND_COUNT
"""ロンできる牌1つのfloat32: 37行の番号、待ち形、帯の確率×7、帯の確率×点数×7。"""
RON_ROW = struct.Struct(f"<q{RON_FIELDS}f")
"""先頭は、その対局の中での行番号。"""


class RowContradiction(Exception):
    """規則と正解の食い違い。読めない対局とは区別し、作成全体を止める。"""


@dataclass(frozen=True, slots=True)
class GameRows:
    """1対局分。`skipped_opening`は、配牌のままの相手として除いた行数。"""

    rows: bytes
    rons: bytes
    row_count: int
    skipped_opening: int


def decision_selected(game_id: str, event_index: int, salt: str, keep: int) -> bool:
    """打牌判断を`1/keep`だけ、正解を見ずに選ぶ。"""
    if keep == 1:
        return True
    digest = hashlib.sha256(f"{salt}:{game_id}:{event_index}".encode()).digest()
    return int.from_bytes(digest[:8]) % keep == 0


def game_rows(
    events: Iterable[object], game_id: str, *, salt: str = "", keep: int = 1
) -> GameRows:
    """1対局を行にする。正解と規則が矛盾すれば`RowContradiction`にする。"""
    rows, rons = bytearray(), bytearray()
    count = skipped = 0
    for discard in recorded_discards(events):
        if not decision_selected(game_id, discard.event_index, salt, keep):
            continue
        public = discard.policy_input
        playable = discardable_tiles(public)
        for state, activity in zip(
            discard.full_states, discard.activities, strict=True
        ):
            opponent = state.opponent
            if opening_hand_unchanged(public, opponent, activity):
                skipped += 1
                continue
            zeros = certain_ron_illegal_tile_types(
                public, opponent, history_complete=activity.gaps == 0
            )
            truth = deal_in_truth(state)
            possible = shape_masks(public, opponent, zeros)
            label = bytearray([EXCLUDED]) * len(TILE_TYPES)
            for index, row in enumerate(truth.rows):
                tile_type = row.tile.tile_type
                position = tile_type_index(tile_type)
                if row.shape is None:
                    if row.available and tile_type not in zeros and possible[position]:
                        label[position] = 0
                    continue
                if tile_type in zeros:
                    raise RowContradiction("a certain zero tile can be ronned")
                if not possible[position] >> (row.shape - 1) & 1:
                    raise RowContradiction("an impossible wait shape occurred")
                label[position] = int(row.shape)
                rons += RON_ROW.pack(
                    count,
                    index,
                    int(row.shape),
                    *map(float, row.bands),
                    *map(float, row.band_points),
                )
            counted = {
                tile
                for tile in playable
                if tile.tile_type not in zeros
                and possible[tile_type_index(tile.tile_type)]
            }
            types = {tile.tile_type for tile in counted}
            if any(label[tile_type_index(t)] == EXCLUDED for t in types):
                raise RowContradiction("a discardable tile has no truth")
            rows += encode(public, opponent, activity, zeros)
            rows += bytes(
                (
                    discard.round_index,
                    int(opponent),
                    layer_index(public, opponent),
                    turn_band_index(public),
                    opponent == state.dealer_seat,
                    truth.tenpai,
                )
            )
            rows += label
            rows += possible
            rows += bytes(tile_type in types for tile_type in TILE_TYPES)
            rows += tile_classes(public, opponent, zeros)
            rows += bytes(tile in counted for tile in DEAL_IN_TILES)
            count += 1
    if len(rows) != count * ROW_WIDTH:
        raise RowContradiction("row width mismatch")
    return GameRows(bytes(rows), bytes(rons), count, skipped)


def write_rows(
    path: Path, games: Iterable[tuple[str, GameRows]], info: dict[str, object]
) -> dict[str, object]:
    """対局を渡された順に書く。既存のfolderは上書きしない。

    `rows.u8`（固定長の行）・`rons.bin`（ロンできる牌）・`index.json`（対局ごとの行数と
    hash）の3つのfileになる。
    """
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


__all__ = [
    "EXCLUDED",
    "ROW_COLUMNS",
    "ROW_DEFINITION",
    "ROW_WIDTH",
    "RON_FIELDS",
    "RON_ROW",
    "GameRows",
    "RowContradiction",
    "decision_selected",
    "game_rows",
    "write_rows",
]
