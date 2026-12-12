# 研究ロードマップの現在地

2026-12-12 JST。現行Issueに基づく整理。artifactの再実行監査は行っていない。
長期能力は[project roadmap](https://github.com/lisbun/lisjong-project/blob/main/docs/roadmap.md)、
配分は[project #84](https://github.com/lisbun/lisjong-project/issues/84)、Learning内部は[#74](https://github.com/lisbun/lisjong-project/issues/74)を正本とする。

## 開発と独立研究

- [Policy状態](policy-status.md)のHeuristic Stableはplacement-aware-speed-call、Learning Stableはexact L2a M1+R1。Arena #582の採用根拠、#583 / #588と最後のDIRECT指定は保存。Overallは廃止。
- Heuristic DevelopmentはRR。新規Learningはlisjong-learningで通常打牌BCを第一候補にMVPを設計し、Developmentは未指定。旧来の学習順序や自律loopの再開を前提にしない。

## lisjongの残件と直近完了

| Issue | 現在の状態 | 次の条件・作業 |
| --- | --- | --- |
| [#285](https://github.com/lisbun/lisjong/issues/285) リーチ者の構造的待ち推定v2 | select・formal経路実装済み、独立formal test未実行 | 既存のpin・seed・凍結条件と実行承認を維持。A1精度とA2提供範囲を別判定。棋力主張・Policy統合・MVPの前提にしない |
| [#286](https://github.com/lisbun/lisjong/issues/286) 門前非リーチ者の待ち推定 | DEFERRED | 損失集中の証拠または予算配分の判断後、正例supportを得るpopulationを設計。未提供はNone |
| [#387](https://github.com/lisbun/lisjong/issues/387) | RRを親とした6候補とshadow実装済み | 発動頻度測定・SELECT・CONFIRMは未実行、実行と資源配分は個別判断 |
| [#368](https://github.com/lisbun/lisjong/issues/368) L2a対Arm Y | 比較・昇格とも完了 | 後続のOverallはArena #583で完了（Heuristic superior）。段階2の外部棋譜追加学習は別Issue・未開始 |
| 打牌行動尤度による他家待ち推定（Issueなし） | 研究候補・DEFERRED（[project #84](https://github.com/lisbun/lisjong-project/issues/84#issuecomment-6963636607)） | 原則#285のA1結果または終了判断の後に再検討。#285のselect用seed `933000..933399`とformal test用seedを使わない。新規モデル・学習・seed予約なし |

## 完了した実験の扱い

| 系列 | 固定した結論 | 継続境界 |
| --- | --- | --- |
| L2a模倣 / CALL特徴追加 | #318: 打牌・Chi NOT ESTABLISHED、Pon PARTIAL。#326: NOT-SUPPORTED-DEVELOPMENT | family昇格で模倣結果を変更しない。OFFLINE-EVAL再利用なし |
| R1価値学習 | Arena #550: NOT-PREDICTIVE | 今回実験終了、系列は再開条件付き保留。具体的新仮説なしに作業を割り当てない |
| P1価値学習 | Arena #558: NOT-PREDICTIVE | 今回実験終了、E4へ進まない。系列全体の棄却ではない |
| リーチ下1向聴の押し引き RR / 打点推定版 | #379: RRのみSUPPORTED-DEVELOPMENT（東1局）。Arena #591: 半荘INCONCLUSIVE-DEVELOPMENT。#384: 打点推定版NOT-SUPPORTED-DEVELOPMENT | RRは開発版に指定。#384は昇格させず救済しない。#377 / #379 / #384 / Arena #591の標本を合算しない |
| paijia v1 / genbutsu v1 / call-value v1 / H5 | Arena #522: NOT-RECONFIRMED、#526/#536: STOP-LOW-ACTIVATION、#542: STOP-NO-SIGNAL | 既定候補へ戻さず、追加seed・条件緩和で救済しない |

旧#573はSTOP / INVALID・seed RETIRED、#582はCOMMITTED。#588初回はRETIRED、正式分はCOMMITTED。使用済みTEST・開発seedは独立評価へ流用しない。#297は[Project #97](https://github.com/lisbun/lisjong-project/issues/97)への集約で終了。
新規対局・学習・seed予約・課金・稼働bot切替・自律loop開始は、この文書整理の範囲外。
