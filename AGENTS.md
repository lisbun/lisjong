# lisjong

今後のAI開発（共通計算、牌譜の復元、正解作成、学習・予測、対局比較）をここで行う（[ADR 0014](https://github.com/lisbun/lisjong-project/blob/main/docs/decisions/0014-consolidate-ai-development-in-lisjong.md)、移行は[Project #175](https://github.com/lisbun/lisjong-project/issues/175)）。

**作業の前に[開発の共通ルール](https://github.com/lisbun/lisjong-project/blob/main/docs/development-rules.md)を読む。** 要点: 予測に相手の手牌や未来を入れない。課金・ランク戦・公開・新しい牌譜や依存の追加は事前承認。秘密情報・牌譜・モデルをcommitしない。mainへ直接pushせず、自動テストの成功後にmergeする。

## 固有の決まり

- 依存は「対局比較 → 予測 → 共通計算」と「学習 → 牌譜の復元・正解作成 → 共通計算」の向きだけ。学習と予測は、特徴量とモデルの定義だけを共有する。
- 予測のコードは、正解作成・復元・学習のコードを間接的にも読み込まない。相手の実手牌だけを変えても予測の入力と出力が変わらないことをテストする。
- 共通計算は、機械学習ライブラリとRiichiEnvがなくても動く状態を保つ。どちらも追加オプションとし、必要な時だけ読み込む。RiichiEnvやRiichiLab固有の型をPolicyへ持ち込まない。
- 未知の形式、版や識別子の食い違いは、推測で補わずに止める。モデルの読み込みで任意のコードを実行しない。
- 純粋なHeuristicの棋力強化は原則終了した（[Project #84](https://github.com/lisbun/lisjong-project/issues/84)）。保守、共通計算、具体的なHybrid・解析の用途だけを対象にする。Hybridでは、学習部品が担う判断と、固定した親の寄与を分けて比較する。
- Arena・Learningからは使う部分だけを移し、移動と機能の変更を同じPRに混ぜない。移した後はここを正本とする。Learningから移す範囲は[Project #175](https://github.com/lisbun/lisjong-project/issues/175)に従う。
- Rustの拡張は必須。移植と戦術の変更を分け、Pythonとの一致を確かめる。

設計は[Architecture](docs/architecture.md)、Policyの版は[Policy状態](docs/policy-status.md)を見る。

## 確認

通常版CPython 3.14を使う。変更に関係するテストと、`python -m ruff format --check .`・`python -m ruff check .` を手元で実行する。全件（`python -m unittest discover -s tests -v`）はGitHub Actionsで確認する。
