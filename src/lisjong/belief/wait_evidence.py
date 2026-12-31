"""打牌判断で見えている枚数による待ち形の除外根拠。確率やロン可否は返さない。"""

from collections import Counter
from dataclasses import dataclass

from lisjong.belief.canonical_axes import tile_type_from_index, tile_type_index
from lisjong.belief.tile_conservation import derive_remaining_tile_inventory
from lisjong.belief.wait_shape_support import wait_shape_support
from lisjong.policy_contract import (
    MeldKind,
    PolicyInput,
    Seat,
    Tile,
    TileCategory,
    TileType,
)

_TYPES = tuple(map(tile_type_from_index, range(34)))
_ORPHANS = tuple(
    t for t in _TYPES if t.category is TileCategory.HONOR or t.rank in (1, 9)
)


@dataclass(frozen=True, slots=True)
class TileNeed:
    tile: TileType
    required: int
    unseen: int


@dataclass(frozen=True, slots=True)
class ShapeEvidence:
    """reason が None なら必要条件を通過。相手の手牌全体の成立までは保証しない。"""

    shape: str
    needs: tuple[TileNeed, ...]
    reason: str | None
    # 追加で対子が必要な異なる牌種の数と、その候補。
    pairs_needed: int = 0
    pair_options: tuple[TileNeed, ...] = ()


@dataclass(frozen=True, slots=True)
class WaitEvidence:
    opponent: Seat
    candidate: Tile
    unseen: int
    shapes: tuple[ShapeEvidence, ...]

    @property
    def remaining_shapes(self) -> tuple[str, ...]:
        return tuple(item.shape for item in self.shapes if item.reason is None)


def _validate_snapshot(state: PolicyInput) -> None:
    if not state.round.dora_indicators:
        raise ValueError("missing dora indicator")
    if (
        len(state.own_hand.concealed_tiles)
        + 3 * len(state.players[state.self_seat].melds)
        != 14
    ):
        raise ValueError("not an own discard decision")
    orders = [d.order for p in state.players for d in p.discards]
    if sorted(orders) != list(range(len(orders))):
        raise ValueError("missing or duplicate discard order")
    calls = Counter()
    melds = Counter()
    for owner, player in enumerate(state.players):
        if len(player.melds) > 4:
            raise ValueError("too many melds")
        for discard in player.discards:
            if discard.called_by is not None:
                calls[owner, discard.called_by, discard.tile] += 1
        for meld in player.melds:
            if meld.from_seat is not None:
                if owner == meld.from_seat or (
                    meld.kind is MeldKind.CHI and (owner - meld.from_seat) % 4 != 1
                ):
                    raise ValueError("inconsistent caller")
                melds[meld.from_seat, owner, meld.called_tile] += 1
    if calls != melds:
        raise ValueError("called discards and melds disagree")


def _shapes(
    t: TileType, counts: tuple[int, ...], melds: int
) -> tuple[ShapeEvidence, ...]:
    support = wait_shape_support(t, counts)

    def need(tile: TileType, n: int = 1) -> TileNeed:
        return TileNeed(tile, n, counts[tile_type_index(tile)])

    def pair_choices(tiles: tuple[TileType, ...]) -> tuple[TileNeed, ...]:
        return tuple(
            need(x, 2) for x in tiles if x != t and counts[tile_type_index(x)] >= 2
        )

    def normal(name: str, offsets: tuple[int, ...]) -> ShapeEvidence:
        if offsets and (
            t.category is TileCategory.HONOR
            or (name == "ryanmen_low_side" and t.rank == 7)
            or (name == "ryanmen_high_side" and t.rank == 3)
            or any(not 1 <= t.rank + k <= 9 for k in offsets)
        ):
            return ShapeEvidence(name, (), "rank")
        req = tuple(need(TileType(t.category, t.rank + k)) for k in offsets) or (
            need(t, 2 if name == "shanpon" else 1),
        )
        if name != "tanki" and melds == 4:
            reason = "no_meld_slot"
        elif not getattr(support, name):
            reason = "shortage"
        else:
            reason = None
        return ShapeEvidence(name, req, reason)

    shapes = [
        normal("tanki", ()),
        normal("shanpon", ()),
        normal("kanchan", (-1, 1)),
        normal("penchan", (-2, -1) if t.rank == 3 else (1, 2))
        if t.rank in (3, 7)
        else ShapeEvidence("penchan", (), "rank"),
        normal("ryanmen_low_side", (1, 2)),
        normal("ryanmen_high_side", (-2, -1)),
    ]
    # 七対子の単騎と国士の二通り。暗槓も特殊形を除外する。
    if melds:
        shapes.extend(
            ShapeEvidence(name, (), "meld")
            for name in ("chiitoitsu", "kokushi_single", "kokushi_thirteen")
        )
        return tuple(shapes)
    pairs = pair_choices(_TYPES)
    reason = "shortage" if not support.tanki else "pairs" if len(pairs) < 6 else None
    shapes.append(ShapeEvidence("chiitoitsu", (need(t),), reason, 6, pairs))
    for single, name in ((True, "kokushi_single"), (False, "kokushi_thirteen")):
        if t not in _ORPHANS:
            shapes.append(ShapeEvidence(name, (), "rank"))
            continue
        # 単面なら和了牌以外の12種とそのうち1種の対子。十三面なら全13種。
        req = tuple(need(x) for x in _ORPHANS if not single or x != t)
        pairs = pair_choices(_ORPHANS) if single else ()
        reason = None
        if any(x.unseen == 0 for x in req):
            reason = "shortage"
        elif single and not pairs:
            reason = "pairs"
        shapes.append(ShapeEvidence(name, req, reason, int(single), pairs))
    return tuple(shapes)


def explain_wait_shapes(
    state: PolicyInput, candidate: Tile, opponent: Seat
) -> WaitEvidence:
    """打牌前の観測を使用。欠測・矛盾は例外とし、呼出側で解説を保留する。

    候補の物理牌は自手で既に計上済み。候補を河へ足さない。
    """
    if (
        not isinstance(state, PolicyInput)
        or not isinstance(candidate, Tile)
        or not isinstance(opponent, Seat)
    ):
        raise TypeError("expected PolicyInput, Tile and Seat")
    if opponent == state.self_seat or candidate not in state.own_hand.concealed_tiles:
        raise ValueError("expected an opponent and a held tile")
    _validate_snapshot(state)
    counts = derive_remaining_tile_inventory(state).remaining_tile_counts
    t = candidate.tile_type
    return WaitEvidence(
        opponent,
        candidate,
        counts[tile_type_index(t)],
        _shapes(t, counts, len(state.players[opponent].melds)),
    )
