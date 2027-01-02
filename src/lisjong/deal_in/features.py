"""放銃率モデルの入力。判断者から見える情報だけを使い、標準ライブラリだけで動く。

入力は1行`FEATURE_COUNT` byteの整数列で、`FEATURE_SCALES`で割って使う。相手の実手牌・
見逃しの事実・名前を渡す引数はない。`live_wall_tiles_remaining`は作る側で起点が違うため
使わず、`remaining_draws`を使う。
"""

from collections.abc import Mapping

from lisjong.belief.canonical_axes import (
    red_five_index,
    tile_type_index,
    wind_for_seat,
    wind_index,
)
from lisjong.belief.opponent_activity import Activity
from lisjong.belief.tile_conservation import derive_remaining_tile_inventory
from lisjong.deal_in.estimate import ZeroReason
from lisjong.deal_in.rules import possible_shapes, remaining_draws
from lisjong.policy_contract.meld import MeldKind, PublicMeld
from lisjong.policy_contract.policy_input import PolicyInput
from lisjong.policy_contract.riichi import RiichiState
from lisjong.policy_contract.seat import Seat
from lisjong.policy_contract.tile import Tile, TileCategory, TileType
from lisjong.policy_contract.wind import Wind

FEATURE_DEFINITION = "deal-in-public-features-v2"

TILE_TYPES = tuple(
    TileType(category, rank)
    for category, ranks in (
        (TileCategory.MANZU, 9),
        (TileCategory.PINZU, 9),
        (TileCategory.SOUZU, 9),
        (TileCategory.HONOR, 7),
    )
    for rank in range(1, ranks + 1)
)
_TILE_COUNT = len(TILE_TYPES)
_EARLY_DISCARDS = 6
_SEATS = ("target", "other1", "other2", "self")
"""相手、相手の下家から順に残りの2人、判断者。"""

_TILE_CHANNELS = (
    ("own_hand", 4),
    ("unseen", 4),
    ("dora", 4),
    *(
        (f"{seat}_{part}_{kind}", 2)
        for seat in _SEATS
        for part in ("early", "late")
        for kind in ("tedashi", "tsumogiri")
    ),
    ("target_riichi_tile", 1),
    ("target_last_tedashi", 1),
    ("passed_after_riichi", 1),
    ("passed_since_last_discard", 1),
    ("target_called", 1),
    *((f"{seat}_meld", 4) for seat in _SEATS),
)
_RED_CHANNELS = ("own", "unseen", "target_river", "target_meld")
_SCALARS = (
    ("turn", 18),
    ("remaining_draws", 70),
    ("after_east", 1),
    *(
        (f"{stage}{part}", 1)
        for stage in ("south3", "all_last")
        for part in (
            "",
            "_target_top",
            "_target_cheap_win",
            "_target_within_mangan",
            "_target_dealer",
        )
    ),
    *((f"target_wind_{i}", 1) for i in range(4)),
    *((f"self_wind_{i}", 1) for i in range(4)),
    *((f"target_position_{i}", 1) for i in range(1, 4)),
    *((f"{seat}_score", 50) for seat in _SEATS),
    ("honba", 4),
    ("riichi_sticks", 4),
    *((f"{seat}_riichi", 1) for seat in _SEATS),
    ("target_turns_since_riichi", 18),
    *((f"target_{kind.name.lower()}", 4) for kind in MeldKind),
    *((f"{seat}_open_melds", 4) for seat in _SEATS),
    ("target_discards", 18),
    ("target_opportunities", 18),
    ("target_tsumogiri", 18),
    ("target_tsumogiri_streak", 18),
    ("target_forced", 18),
    ("after_call", 1),
    ("dora_indicators", 5),
)

FEATURE_NAMES = (
    *(f"{name}:{index}" for name, _ in _TILE_CHANNELS for index in range(_TILE_COUNT)),
    *(f"red_{name}:{suit}" for name in _RED_CHANNELS for suit in range(3)),
    *(name for name, _ in _SCALARS),
)
FEATURE_SCALES = (
    *(float(scale) for _, scale in _TILE_CHANNELS for _ in range(_TILE_COUNT)),
    *(1.0 for _ in _RED_CHANNELS for _ in range(3)),
    *(float(scale) for _, scale in _SCALARS),
)
FEATURE_COUNT = len(FEATURE_NAMES)
_CHANNEL = {name: i * _TILE_COUNT for i, (name, _) in enumerate(_TILE_CHANNELS)}
_RED_START = len(_TILE_CHANNELS) * _TILE_COUNT
_SCALAR_START = _RED_START + len(_RED_CHANNELS) * 3
_SCALAR = {name: _SCALAR_START + i for i, (name, _) in enumerate(_SCALARS)}

LAYERS = ("riichi", "open1", "open2", "open3", "dama")
TURN_BANDS = ("01-06", "07-12", "13-")
TILE_CLASSES = (
    *(
        f"{ranks}_{suji}"
        for ranks in ("19", "28", "37")
        for suji in ("no_suji", "suji")
    ),
    *(f"456_{suji}" for suji in ("no_suji", "half_suji", "suji")),
    *(f"honor_visible{count}" for count in range(5)),
)
"""比較対象の出現率の表で使う、牌の分類。"""


def open_meld_count(melds: tuple[PublicMeld, ...]) -> int:
    return sum(meld.kind is not MeldKind.ANKAN for meld in melds)


def layer_index(policy_input: PolicyInput, opponent: Seat) -> int:
    player = policy_input.players[int(opponent)]
    if player.riichi is not RiichiState.NONE:
        return 0
    calls = open_meld_count(player.melds)
    return 4 if calls == 0 else min(calls, 3)


def turn_band_index(policy_input: PolicyInput) -> int:
    turn = len(policy_input.players[int(policy_input.self_seat)].discards) + 1
    return 0 if turn <= 6 else 1 if turn <= 12 else 2


def after_call(policy_input: PolicyInput) -> bool:
    """チー・ポンの直後（ツモらずに切る判断）か。"""
    melds = policy_input.players[int(policy_input.self_seat)].melds
    return (
        policy_input.own_hand.drawn_tile is None
        and bool(melds)
        and melds[-1].kind in (MeldKind.CHI, MeldKind.PON)
    )


def _swap_call_types(meld: PublicMeld) -> set[TileType]:
    """チー・ポンの直後に切れない牌種（喰い替えの現物と筋）。"""
    called = meld.called_tile.tile_type
    banned = {called}
    if meld.kind is MeldKind.CHI:
        ranks = sorted(tile.tile_type.rank for tile in meld.tiles)
        if called.rank == ranks[0] and ranks[2] < 9:
            banned.add(TileType(called.category, ranks[2] + 1))
        elif called.rank == ranks[2] and ranks[0] > 1:
            banned.add(TileType(called.category, ranks[0] - 1))
    return banned


def discardable_tiles(policy_input: PolicyInput) -> frozenset[Tile]:
    """判断者がこの打牌で実際に切れる牌。

    立直成立後はツモ牌だけ。チー・ポンの直後は喰い替えになる牌を除く。立直の宣言牌に
    選べる牌の制限は扱わない（宣言するかどうかも選べるため）。
    """
    hand = policy_input.own_hand
    player = policy_input.players[int(policy_input.self_seat)]
    if player.riichi is RiichiState.ACCEPTED:
        if hand.drawn_tile is None:
            raise ValueError("a riichi player must have a drawn tile")
        return frozenset((hand.drawn_tile,))
    if not after_call(policy_input):
        return frozenset(hand.concealed_tiles)
    banned = _swap_call_types(player.melds[-1])
    return frozenset(
        tile for tile in hand.concealed_tiles if tile.tile_type not in banned
    )


def shape_masks(
    policy_input: PolicyInput, opponent: Seat, zeros: Mapping[TileType, ZeroReason]
) -> bytes:
    """34牌種ごとの、ロンされ得る待ち形1〜5のbit（`possible_shapes`。形1が最下位）。

    確実にロンされない牌（`zeros`）は全て0にする。学習では除く牌なので予測値に意味が
    なく、残すと待ちの数の見込み（`network.log_wait_total`）を通じて他の牌を動かす。
    """
    counts = derive_remaining_tile_inventory(policy_input).remaining_tile_counts
    has_melds = bool(policy_input.players[int(opponent)].melds)
    return bytes(
        0
        if tile_type in zeros
        else sum(
            allowed << bit
            for bit, allowed in enumerate(
                possible_shapes(tile_type, counts, has_melds=has_melds, zeros=zeros)
            )
        )
        for tile_type in TILE_TYPES
    )


def tile_classes(
    policy_input: PolicyInput, opponent: Seat, zeros: Mapping[TileType, ZeroReason]
) -> bytes:
    """34牌種の`TILE_CLASSES`の番号。筋は相手の河と、立直後に通った牌で決める。"""
    passed = {
        discard.tile.tile_type
        for discard in policy_input.players[int(opponent)].discards
    } | {
        tile_type
        for tile_type, reason in zeros.items()
        if reason is ZeroReason.PASSED_AFTER_RIICHI
    }
    unseen = derive_remaining_tile_inventory(policy_input).remaining_tile_counts
    result = bytearray()
    for index, tile_type in enumerate(TILE_TYPES):
        category, rank = tile_type.category, tile_type.rank
        if category is TileCategory.HONOR:
            result.append(9 + 4 - unseen[index])
            continue
        suji = sum(
            TileType(category, other) in passed
            for other in (rank - 3, rank + 3)
            if 1 <= other <= 9
        )
        if 4 <= rank <= 6:
            result.append(6 + suji)
        else:
            result.append(2 * (min(rank, 10 - rank) - 1) + suji)
    return bytes(result)


def closing_flags(policy_input: PolicyInput, opponent: Seat) -> dict[str, bool]:
    """相手から見た、ラス前（南3局）とオーラスの条件。

    南4局と、西入後の全ての局をオーラスとする。

    西入後は例が少なく、点数の条件で手の作り方が変わる点は南4局と同じなので分けない。
    `cheap_win`は1,000点、`within_mangan`は8,000点を相手だけに足して（本場・供託を
    含む）、他の3人の最高点を超えること。目安であり、次は数えない: トップからの和了で
    相手の点が減る分、親の満貫が12,000点であること、同点の時の席順。
    """
    state = policy_input.round
    scores = [player.score for player in policy_input.players]
    own = scores.pop(int(opponent))
    last = state.round_wind in (Wind.WEST, Wind.NORTH) or (
        state.round_wind is Wind.SOUTH and state.hand_number == 4
    )
    extra = 1000 * state.riichi_sticks + 300 * state.honba
    best = max(scores)
    top = own > best
    cheap = not top and own + 1000 + extra > best
    parts = {
        "": True,
        "_target_top": top,
        "_target_cheap_win": cheap,
        "_target_within_mangan": (not top and not cheap and own + 8000 + extra > best),
        "_target_dealer": opponent == state.dealer_seat,
    }
    south3 = state.round_wind is Wind.SOUTH and state.hand_number == 3
    return {
        f"{stage}{name}": here and value
        for stage, here in (("south3", south3), ("all_last", last))
        for name, value in parts.items()
    }


def _dora_type(indicator: TileType) -> TileType:
    if indicator.category is not TileCategory.HONOR:
        return TileType(indicator.category, indicator.rank % 9 + 1)
    if indicator.rank <= 4:
        return TileType(TileCategory.HONOR, indicator.rank % 4 + 1)
    return TileType(TileCategory.HONOR, (indicator.rank - 4) % 3 + 5)


def encode(
    policy_input: PolicyInput,
    opponent: Seat,
    activity: Activity,
    zeros: Mapping[TileType, ZeroReason],
) -> bytes:
    """1人の相手への予測の入力。`zeros`は`certain_ron_illegal_tile_types`の結果。"""
    if opponent == policy_input.self_seat or activity.opponent != opponent:
        raise ValueError("opponent and activity must be the same other seat")
    row = bytearray(FEATURE_COUNT)

    def add(channel: str, tile_type: TileType) -> None:
        row[_CHANNEL[channel] + tile_type_index(tile_type)] += 1

    def put(name: str, value: int) -> None:
        if value < 0:
            raise ValueError(f"{name} must not be negative")
        row[_SCALAR[name]] = min(value, 255)

    def red(channel: int, tile: Tile) -> None:
        if tile.is_red:
            row[_RED_START + channel * 3 + red_five_index(tile.tile_type.category)] = 1

    own_seat = int(policy_input.self_seat)
    target = int(opponent)
    others = [s for s in ((target + step) % 4 for step in range(1, 4)) if s != own_seat]
    seats = dict(zip(_SEATS, (target, *others, own_seat), strict=True))
    players = policy_input.players
    player = players[target]

    for tile in policy_input.own_hand.concealed_tiles:
        add("own_hand", tile.tile_type)
        red(0, tile)
    inventory = derive_remaining_tile_inventory(policy_input)
    start = _CHANNEL["unseen"]
    row[start : start + _TILE_COUNT] = bytes(inventory.remaining_tile_counts)
    row[_RED_START + 3 : _RED_START + 6] = bytes(inventory.remaining_red_five_counts)
    for indicator in policy_input.round.dora_indicators:
        add("dora", _dora_type(indicator.tile_type))

    for name, seat in seats.items():
        for index, discard in enumerate(players[seat].discards):
            part = "early" if index < _EARLY_DISCARDS else "late"
            kind = "tsumogiri" if discard.tsumogiri else "tedashi"
            add(f"{name}_{part}_{kind}", discard.tile.tile_type)
        for meld in players[seat].melds:
            for tile in meld.tiles:
                add(f"{name}_meld", tile.tile_type)
        put(f"{name}_score", max(players[seat].score, 0) // 500)
        put(f"{name}_riichi", players[seat].riichi is not RiichiState.NONE)
        put(f"{name}_open_melds", open_meld_count(players[seat].melds))

    tedashi = None
    since_riichi = 0
    declared = player.riichi_declaration_discard_order
    for discard in player.discards:
        red(2, discard.tile)
        if not discard.tsumogiri:
            tedashi = discard.tile.tile_type
        if declared is not None and discard.order == declared:
            add("target_riichi_tile", discard.tile.tile_type)
        if declared is not None and discard.order > declared:
            since_riichi += 1
    if tedashi is not None:
        add("target_last_tedashi", tedashi)
    for tile_type, reason in zeros.items():
        if reason is ZeroReason.PASSED_AFTER_RIICHI:
            add("passed_after_riichi", tile_type)
        elif reason is ZeroReason.PASSED_SINCE_LAST_DISCARD:
            add("passed_since_last_discard", tile_type)
    for meld in player.melds:
        row[_SCALAR[f"target_{meld.kind.name.lower()}"]] += 1
        if meld.called_tile is not None:
            add("target_called", meld.called_tile.tile_type)
        for tile in meld.tiles:
            red(3, tile)

    round_state = policy_input.round
    dealer = round_state.dealer_seat
    put("turn", len(players[own_seat].discards) + 1)
    put("remaining_draws", remaining_draws(policy_input))
    put("after_east", round_state.round_wind is not Wind.EAST)
    for name, value in closing_flags(policy_input, opponent).items():
        put(name, value)
    put(f"target_wind_{wind_index(wind_for_seat(opponent, dealer))}", 1)
    put(f"self_wind_{wind_index(wind_for_seat(policy_input.self_seat, dealer))}", 1)
    put(f"target_position_{(target - own_seat) % 4}", 1)
    put("honba", round_state.honba)
    put("riichi_sticks", round_state.riichi_sticks)
    put("target_turns_since_riichi", since_riichi)
    put("target_discards", len(player.discards))
    put("target_opportunities", activity.opportunities)
    put("target_tsumogiri", activity.tsumogiri)
    put("target_tsumogiri_streak", activity.streak)
    put("target_forced", activity.forced)
    put("after_call", after_call(policy_input))
    put("dora_indicators", len(round_state.dora_indicators))
    return bytes(row)


__all__ = [
    "FEATURE_COUNT",
    "FEATURE_DEFINITION",
    "FEATURE_NAMES",
    "FEATURE_SCALES",
    "LAYERS",
    "TILE_CLASSES",
    "TILE_TYPES",
    "TURN_BANDS",
    "after_call",
    "closing_flags",
    "discardable_tiles",
    "encode",
    "layer_index",
    "shape_masks",
    "tile_classes",
    "turn_band_index",
]
