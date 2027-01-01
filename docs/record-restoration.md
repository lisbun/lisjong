# 牌譜の復元

`lisjong.records` は、MJAI形式の牌譜を先頭から1回だけ読み、各時点で本人から見える状態を作る。標準ライブラリだけで動き、対局シミュレータを使わない。

```text
牌譜の1行 → project_visible_event(event, 席) → VisibleEvent → PlayerSafeRoundState → snapshot()
```

| モジュール | 役割 |
| --- | --- |
| `mjai_tiles` | 牌表記の変換 |
| `mjai_events` | 1行の検査と、席から見える情報への絞り込み |
| `player_safe` | 局の状態の組み立てと、ある時点の固定 |

- 他家の配牌・ツモ牌、終局時に公開される手牌と裏ドラは `VisibleEvent` に入れない。4席分を別々に作るので、正解を作る側は、相手の席の状態から実手牌を取り出せる。予測のコードからは読み込まない。
- 未知の種類・表記、欠けた項目、手牌の枚数の不一致は、推測で補わず `MjaiReplayError` で止める。理由は `UnsupportedReason` で分け、牌譜の中身は含めない。
- `round_start_seat_scores` と `round_start_riichi_sticks` は局開始時の値。立直の供託による移動を含まない。
- 合法手の一覧や、牌譜に現れない「鳴かなかった」判断は作らない。

牌譜そのものはリポジトリに入れない。テストは手作りの牌譜だけを使う。

`lisjong-arena`（`36f4273`）の `riichilab_downstream_qualification` から、使う部分だけを処理を変えずに移した。今後はここを正本とする。
