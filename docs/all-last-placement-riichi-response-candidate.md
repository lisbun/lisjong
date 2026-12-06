# オーラスの着順変化による押し引き: RRへの追加候補（#387）

`lisjong.policies.AllLastPlacementRiichiResponsePolicy` の仕様である。
未昇格の実験候補で、#377の候補 RR（`RiichiResponsePlacementAwareSpeedCallPolicy`、
`push-dora-1 / push-wall-24 / fold-dora-1`、[仕様](riichi-response-candidate.md)）をexact parentとし、
Champion・RRは書き換えない。Familyは Heuristic（手書き規則。学習モデルなし）。
正本の仕様は[#387本文（仕様v2）](https://github.com/lisbun/lisjong/issues/387)で、本書はその実装上の対応を記す。

```python
from lisjong.policies import (
    AllLastPlacementParameters,
    AllLastPlacementRiichiResponsePolicy,
    AllLastPlacementRules,
    all_last_placement_search_space,
)

parameters = AllLastPlacementParameters(
    deal_in_points=3900, rules=AllLastPlacementRules.BOTH
)
policy = AllLastPlacementRiichiResponsePolicy(parameters)
parameters.identity  # "riichi-response-all-last-placement-v1:deal-in-3900:rules-both"
```

## ゲート

次をすべて満たす打牌判断だけを対象とする。点数状況mode（`NORMAL` / `ALL_LAST_TOP_SPEED` /
`ALL_LAST_LAST_VALUE`）は問わない。判定はこの順で行い、`AllLastPlacementStage`で表す。

| stage | 条件 |
| --- | --- |
| `NO_OPPONENT_RIICHI` | 他家リーチ（`DECLARED`を含む）がない |
| `NOT_ALL_LAST` | オーラスでない（Championの`_is_all_last`と同じ: 南4局・西入以降） |
| `NOT_ONE_SHANTEN` | 聴牌にできる、または打牌後の最小向聴数が2以上（RRと同じ） |
| `TIE_EXCLUDED` | 現在・和了・いずれかの放銃シナリオで、自分の点数が他家の誰かと同点 |
| `NO_RULE` | ゲート内だが、PUSH / FOLDの条件がどちらも成り立たない |
| `PUSH` / `FOLD` | 下の規則の条件が成り立つ |

`TIE_EXCLUDED`以降を「ゲート到達」（`gate_reached`）とする。

## 点数移動のモデルと着順

`PolicyInput`の公開score・本場・供託だけを使う（`placement_scenarios`）。

- 和了: 自分 + G、G = V_real + 1,000 × 供託 + 300 × 本場。他3人は不変
  - V_real は#384の`estimate_one_shanten_hand_value`。自分が親なら関数内の子換算（×2/3）を戻す（×3/2）
- リーチ者 r への放銃: 自分 − (L + 300 × 本場)、r + (L + 300 × 本場 + 1,000 × 供託)。他の2人は不変

着順 = 自分より点数が厳密に高い人数 + 1 を、常に4人全員の点数で数える（非リーチ者に抜かれる放銃も
数える）。相手同士の同点は自分の着順に影響しないため除外しない。値は`Fraction`で扱う。

## 規則と、RRとの優先関係

| 規則 | 条件 | 動作 |
| --- | --- | --- |
| PUSH | rank_win < rank_now、かつ全リーチ者 r で rank_deal(r) ≤ rank_now | 他家リーチを外した入力でChampionに選ばせる |
| FOLD | rank_win = rank_now、かついずれかのリーチ者 r で rank_deal(r) > rank_now | 古典的危険度score（リーチ者ごとの最大）が最小の打牌へ絞ってChampionに選ばせる |

- ゲート内では新規則をRRより先に評価し、発動した規則はRRの条件（共通現物・門前・dora枚数・残り山）を
  意図的に上書きする。Championへは`PlacementAwareSpeedCallPolicy._decide_discard`を直接呼ぶ
  （RRの`_decide_discard`を経由しない）
- 規則が発動しない場合（ゲート外・`TIE_EXCLUDED`・`NO_RULE`、および候補が使わない規則の条件が
  成り立った場合）は、RRの`_decide_discard`へそのまま渡す（RRと完全に同じ動作）
- 打牌以外の判断（和了・立直・鳴き・Pass）、聴牌時・2向聴以上の打牌は変えない
- トップ目ではPUSHが成り立たず、ラス目では rank_deal(r) ≤ rank_now が常に成り立つ

## 探索空間 v1（`all-last-placement-search-space-v1`）

L ∈ {3,900, 8,000}（外側）× 規則 ∈ {push, fold, both}（内側）の6候補を固定順で返す
（`all_last_placement_search_space()`）。

## shadow測定用のanalysis

`analyze_all_last_placement(policy_input, discard_actions, deal_in_points)`は候補の`_decide_discard`と
同じ関数で、stage・V_real・G・rank_now / rank_win / rank_deal を返す。stageは L だけで決まり、
規則の有効化には依存しない。`fires(rules)`がTrueのときだけ候補はRRと異なる経路をとる。

shadow測定では次の3つを区別する。

1. ゲート到達: `gate_reached`
2. 規則発動: `fires(rules)`（候補ごと）
3. 実際の打牌変更: 同じ入力で候補とRRが異なる行動を返すこと（発動しても同じ打牌になり得る）

analysisはPolicy内部の値であり、客観的な対局記録へ混ぜない。

## 既知の限界

#387本文「既知の限界」のとおり。V は「届く確率」ではなく平均的な和了点であり、直撃・自摸時の
相手の減点、連荘・西入は捉えない（一方向に保守的な近似ではない）。リーチ者の打点、和了・放銃確率は
見ない。着順EVの推定ではない。

## 評価

評価計画（半荘の分岐対比較、主指標は全seed × 4席あたりの平均最終pt差）と、既使用seedでの
発動頻度測定の計画は#387で管理する。未評価。
