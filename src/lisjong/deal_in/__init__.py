"""放銃率（この1打で相手1人に即時に放銃する確率）の定義・公開情報の規則・正解。

Issue lisbun/lisjong#421。仕様は`docs/deal-in-probability.md`を正本とする。

- `estimate`: 待ち形・点数帯の定義と、出力の型
- `rules`: 判断者から見える情報だけを使う規則と、予測から出力への組立て
- `truth`: 相手の実手牌を使う正解作成。学習と採点だけが使う

このpackageからは何も再exportしない。`truth`は`estimate`だけを共有し、推論側
（`estimate` / `rules`）は`truth`も既存の正解moduleも、間接的にも読み込まない。
"""
