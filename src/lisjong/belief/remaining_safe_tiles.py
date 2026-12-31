"""自席の合法打牌ごとに、打牌後の手牌に残る確定安全牌を事前集計する。

安全は特定の相手にロンされないという意味。自身の河に既にある牌種は、
鳴かれた牌も含め、その河の持ち主に対して安全。スジ、壁、一時フリテンや
未確定の未来は使わない。非公開手牌の推定や局内の放銃率とは別の指標。
"""

from dataclasses import dataclass

from lisjong.belief.riichi_safe_tiles import (
    RIICHI_SAFE_TILE_RULE_ASSUMPTION,
    derive_riichi_safe_tiles,
)
from lisjong.policy_contract import DiscardAction, PolicyInput, RiichiState, Seat, Tile


@dataclass(frozen=True, slots=True)
class RemainingSafeTiles:
    """相手一人に対する内訳。対子は2枚、赤と通常の5は同じ安全牌種。"""

    opponent: Seat
    tiles: tuple[Tile, ...]

    @property
    def count(self) -> int:
        return len(self.tiles)


def derive_remaining_safe_tiles(
    policy_input: PolicyInput,
    action: DiscardAction,
    *,
    riichi_rule: str | None = None,
) -> tuple[RemainingSafeTiles, ...]:
    """他家3人を席番号順に返す。自席の打牌判断と合法手を呼び出し側が供給する。

    既定は各相手自身の現物のみ。リーチ後の見逃しと待ち固定の規則を確認済みで、
    既存の規則IDを指定した場合だけ、成立済みかつ宣言位置が分かる相手について
    宣言後に通った牌も加える。仮に今切る牌の通過は仮定しない。
    """
    if not isinstance(policy_input, PolicyInput) or not isinstance(
        action, DiscardAction
    ):
        raise TypeError("expected PolicyInput and DiscardAction")
    if action.actor != policy_input.self_seat:
        raise ValueError("expected an own discard")
    hand = policy_input.own_hand
    remaining = list(hand.concealed_tiles)
    if len(remaining) % 3 != 2 or len(remaining) > 14:
        raise ValueError("expected a pre-discard concealed hand")
    if action.tsumogiri:
        if action.tile != hand.drawn_tile:
            raise ValueError("tsumogiri must match the drawn tile")
    elif action.tile == hand.drawn_tile and remaining.count(action.tile) == 1:
        raise ValueError("the only copy is the draw")
    remaining.remove(action.tile)  # 赤を区別して1枚だけ除く。ツモ牌は手牌に含まれる。

    passed = {}
    if riichi_rule is not None:
        if riichi_rule != RIICHI_SAFE_TILE_RULE_ASSUMPTION:
            raise ValueError("unknown riichi rule")
        seen: set[int] = set()
        for player in policy_input.players:
            previous = -1
            for discard in player.discards:
                if discard.order <= previous or discard.order in seen:
                    raise ValueError("ambiguous discard order")
                previous = discard.order
                seen.add(discard.order)
        passed = {
            item.riichi_seat: item.passed_tile_types
            for item in derive_riichi_safe_tiles(policy_input).by_riichi_player
            if item.declaration_known
        }

    result = []
    for index, player in enumerate(policy_input.players):
        seat = Seat(index)
        if seat == action.actor:
            continue
        safe = {d.tile.tile_type for d in player.discards}
        if player.riichi is RiichiState.ACCEPTED:
            safe.update(passed.get(seat, ()))
        tiles = tuple(t for t in remaining if t.tile_type in safe)
        result.append(RemainingSafeTiles(seat, tiles))
    return tuple(result)
