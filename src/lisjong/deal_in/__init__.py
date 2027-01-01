"""放銃率（この1打で相手1人に即時に放銃する確率）の定義・公開情報の規則・正解。

Issue lisbun/lisjong#421。仕様は`docs/deal-in-probability.md`を正本とする。

- `estimate`: 待ち形・点数帯の定義と、出力の型
- `rules`: 判断者から見える情報だけを使う規則と、予測から出力への組立て
- `features`: モデルの入力、切れる牌、比較対象の牌の分類。公開情報だけを使う
- `network`: 予測モデルと保存形式。PyTorchが必要
- `truth`: 相手の実手牌を使う正解作成。学習と採点だけが使う
- `examples`: 牌譜から学習・採点用の行を作る。`truth`を使う
- `training`: 行の読み込みと学習。PyTorchが必要
- `scoring`: 比較対象、採点、合否の判定。PyTorchが必要
- `calibration`: 区分ごとの補正の係数を決める。PyTorchが必要

このpackageからは何も再exportしない。`truth`は`estimate`だけを共有し、推論側
（`estimate` / `rules` / `features` / `network`）は`truth`も既存の正解moduleも、
間接的にも読み込まない。
"""
