"""MJAIの牌表記から`Tile`への変換。赤5は`"5mr"`のように末尾へ`r`が付く。"""

from lisjong.policy_contract.tile import Tile, TileCategory, TileType

_MJAI_SUIT_CATEGORIES = {
    "m": TileCategory.MANZU,
    "p": TileCategory.PINZU,
    "s": TileCategory.SOUZU,
}

_MJAI_HONOR_TYPES = {
    "E": TileType(TileCategory.HONOR, 1),
    "S": TileType(TileCategory.HONOR, 2),
    "W": TileType(TileCategory.HONOR, 3),
    "N": TileType(TileCategory.HONOR, 4),
    "P": TileType(TileCategory.HONOR, 5),
    "F": TileType(TileCategory.HONOR, 6),
    "C": TileType(TileCategory.HONOR, 7),
}


def tile_from_mjai(pai: str) -> Tile:
    """MJAIの牌表記（例: `"5mr"`、`"1p"`、`"E"`）を`Tile`へ変換する。

    `"0m"`や、隠された牌の`"?"`など、未対応の表記は`ValueError`にする。
    """
    if type(pai) is not str:
        raise TypeError("pai must be a str")

    honor_type = _MJAI_HONOR_TYPES.get(pai)
    if honor_type is not None:
        return Tile(honor_type)

    is_red = pai.endswith("r")
    body = pai[:-1] if is_red else pai
    if len(body) != 2 or body[1] not in _MJAI_SUIT_CATEGORIES or not body[0].isdigit():
        raise ValueError(f"unrecognized MJAI tile: {pai!r}")

    rank = int(body[0])
    if not 1 <= rank <= 9:
        raise ValueError(f"unrecognized MJAI tile: {pai!r}")

    tile_type = TileType(_MJAI_SUIT_CATEGORIES[body[1]], rank)
    return Tile(tile_type, is_red=is_red)


__all__ = ["tile_from_mjai"]
