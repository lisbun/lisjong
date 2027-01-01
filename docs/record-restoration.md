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
| `discards` | 打牌ごとに、予測の入力（`PolicyInput`・相手の行動の集計）と、正解用の完全情報を並べる |

- 他家の配牌・ツモ牌、終局時に公開される手牌と裏ドラは `VisibleEvent` に入れない。4席分を別々に作るので、正解を作る側は、相手の席の状態から実手牌を取り出せる。予測のコードからは読み込まない。
- 未知の種類・表記、欠けた項目、手牌の枚数の不一致は、推測で補わず `MjaiReplayError` で止める。理由は `UnsupportedReason` で分け、牌譜の中身は含めない。
- `round_start_seat_scores` と `round_start_riichi_sticks` は局開始時の値。立直の供託による移動を含まない。
- 合法手の一覧や、牌譜に現れない「鳴かなかった」判断は作らない。

## 打牌ごとの組み立て

`recorded_discards(events)` は、全席の打牌を記録順に返す。予測に渡してよいのは `policy_input` と `activities` だけ。`full_states` は[放銃率の正解](deal-in-probability.md)の作成だけに使う。どちらも、その打牌より前の記録だけから作る。

- 見逃しの振聴は、ロンできる牌が通った時に付ける。立直前は自分の次のツモか打牌で消え、立直後は局の終わりまで残る。役がなくてロンできない牌が通っても付けない。
- 一発は、自分の次の打牌か、誰かの鳴き・槓で消える。河底は、山の最後の牌をツモった直後の打牌だけで、嶺上牌をツモった後は付けない。
- これらは `lisjong-engine` の `project-standard-v1` と同じ条件。RiichiLabの実際のルールと同じかは未確認。
- `live_wall_tiles_remaining` は 70 − ツモの回数で、最後のツモの後に0になる。Arenaの対局接続は 84 から引くため14大きい。モデルを対局につなぐ前に、どちらかへそろえる。
- 壊れた記録は途中で `MjaiReplayError` になる。対局単位で最後まで読めたものだけを採用する。

確認（2027-01-01）: `lisjong-engine`で作った合成20半荘・18,744打牌について、手牌・河・点数・供託・残り枚数・振聴・立直・一発・河底がengineの内部状態と全て一致した。実際の牌譜では未確認。

牌譜そのものはリポジトリに入れない。テストは手作りの牌譜だけを使う。

`lisjong-arena`（`36f4273`）の `riichilab_downstream_qualification` から、使う部分だけを処理を変えずに移した。今後はここを正本とする。
