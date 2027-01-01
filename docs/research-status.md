# 研究ロードマップの現在地

2026-12-26 JST（12-22の整理、12-25のDaily Rating更新と12-23以降の終了・保留判断を反映）。2027-01-01に、T1の完了と#285の終了を反映。現行Issueに基づく整理。artifactの再実行監査は行っていない。
長期能力は[project roadmap](https://github.com/lisbun/lisjong-project/blob/main/docs/roadmap.md)、
全体の目標・評価・予算は[project #84](https://github.com/lisbun/lisjong-project/issues/84)、次世代技術の投資順序は[#155](https://github.com/lisbun/lisjong-project/issues/155)、Learningの方針は[#74](https://github.com/lisbun/lisjong-project/issues/74)を正本とする。

## 開発と独立研究

- [Policy状態](policy-status.md)のHeuristic Stableはplacement-aware-speed-call、Learning Stableはexact L2a M1+R1。Arena #582の採用根拠、#583 / #588と最後のDIRECT指定は保存。Overallは廃止。
- Heuristic DevelopmentはRRのまま。純粋Heuristic単体の積極的な強化は原則終了し、棋力強化はLearning・Hybridに集中する（[Project #84](https://github.com/lisbun/lisjong-project/issues/84)）。[#402](https://github.com/lisbun/lisjong/issues/402)は不採用、[#387](https://github.com/lisbun/lisjong/issues/387)・[#403](https://github.com/lisbun/lisjong/issues/403)は実装済み・棋力未評価のまま投資方針により終了。
- 今後の学習・予測はlisjongで開発する（[Project ADR 0014](https://github.com/lisbun/lisjong-project/blob/main/docs/decisions/0014-consolidate-ai-development-in-lisjong.md)）。lisjong-learningでは、MVPと門前手組みの研究（[S3](https://github.com/lisbun/lisjong-learning/issues/29)）まで完了。M2は研究候補で、現行Heuristicの門前打牌（HS）を超えることは未確認。救済の追加実験や、四人の評価への自動移行はしない。Developmentは未指定。旧来の学習順序や自律loopの再開を前提にしない。
- HandBeliefは[Project #152](https://github.com/lisbun/lisjong-project/issues/152)で扱う。旧HB0は[HB0.2段階B](https://github.com/lisbun/lisjong-arena/issues/647#issuecomment-7994535619)がINVALID、[HB0.3](https://github.com/lisbun/lisjong-arena/issues/657#issuecomment-7994537251)は未実行で終了。旧10＋90卓計画の承認を引き継がず、保全した10卓は監査用のみ（再処理・合算・補充・研究利用なし）。HB-R0の実装・取得・実行は、先行する待ち読み（[#421](https://github.com/lisbun/lisjong/issues/421)）を除きHOLD。T1は完了したので、着手はユーザーが再判断する。#285は正式試験をせずに終了、#286は#152のHB-R5へ引継ぎ済み。
- RiichiLabのDaily Ratingの基準値は、未取得のまま計測を終えた（[Arena #641](https://github.com/lisbun/lisjong-arena/issues/641)、[終了時の記録](https://github.com/lisbun/lisjong-arena/issues/641#issuecomment-8037415915)）。StableとRRの固定配備は1,216半荘と1,272半荘で、順位表の新しい掲載条件（30日で2,000半荘以上）に届かない。**追加runとAWS課金はHOLDのまま。** 測定のための配備の固定は、計測の終了とともに終わった。稼働版の変更には、引き続き個別の承認が要る。次の数値目標の決め方は[project #151](https://github.com/lisbun/lisjong-project/issues/151)、12月分の請求の照合は[project #84](https://github.com/lisbun/lisjong-project/issues/84)で扱う。

## lisjongの残件と直近完了

独立研究の #285 は2027-01-01に終了した。終了した候補と、その証拠も以下に残す。

| Issue | 現在の状態 | 次の条件・作業 |
| --- | --- | --- |
| [#285](https://github.com/lisbun/lisjong/issues/285) リーチ者の構造的待ち推定v2 | CLOSED / Not planned。select・formal経路実装済み、独立200半荘formal testは未実行 | 今後使う予測は[#421](https://github.com/lisbun/lisjong/issues/421)が担当し、試験結果で進め方が変わらないため終了。A1精度・A2提供範囲は未判定で、効果の否定ではない。過去の実行承認は使わず、再開には新しい判断が要る。棋力主張・Policy統合・新規Learningの前提にしない（[終了記録](https://github.com/lisbun/lisjong/issues/285#issuecomment-8272645202)、[保留判断](https://github.com/lisbun/lisjong/issues/285#issuecomment-7964792421)、[最新棚卸](https://github.com/lisbun/lisjong/issues/285#issuecomment-8087396759)） |
| [#286](https://github.com/lisbun/lisjong/issues/286) 門前非リーチ者の待ち推定 | CLOSED / Not planned。仮説と再検討条件は[Project #152](https://github.com/lisbun/lisjong-project/issues/152)のHB-R5に引継ぎ、研究自体はDEFERRED | #152で再検討する理由は、解析での具体的な価値、**または**実戦・開発診断で見つかった守備上の課題（ダマ放銃への損失集中は有力な理由だが、必須ではない）。player-safeな入力と正解を対応付けられ、代表性のある正負のsupportを許容費用で得られる見通しがあるときに、ユーザーが個別に判断する。着手・取得・学習の承認ではない。詳細は#286の旧条件と#152の引継ぎ。旧母集団の正例不足は仮説の否定ではない。未提供はNone |
| [#387](https://github.com/lisbun/lisjong/issues/387) | CLOSED / Not planned。RRを親とした6候補とshadow実装済み | 発動頻度測定・SELECT・CONFIRMは未実行、投資方針により終了。実装・テスト・計画は削除前のcommit [`3e6f591`](https://github.com/lisbun/lisjong/tree/3e6f591b26a2193e0ea82b3ff6f144fa6bbeb7fe)に保存。RRのDevelopment指定は維持（[終了記録](https://github.com/lisbun/lisjong/issues/387#issuecomment-7964792859)） |
| [#403](https://github.com/lisbun/lisjong/issues/403) 序盤の孤立役牌と客風の最終同点 | CLOSED / Not planned。RRを親とした候補を実装済み（PR #405）、Arenaの評価接続も完了 | 対局評価は未実施、単独・統合の追加対局への投資を終了。保存記録では193判断が変わる見込みだが、棋力への効果は未確認。#402の実測分散・費用を転用しない（[終了記録](https://github.com/lisbun/lisjong/issues/403#issuecomment-7964793300)） |
| [#399](https://github.com/lisbun/lisjong/issues/399) 強豪Botとの比較 | 旧550卓の範囲で制約付き完了 | 12/16の拡張は手続NOT-PASS。監査・訂正の履歴・使用範囲の識別だけに使い、新規投資、Policyの実装・採否、教師・学習データの選定、正式評価の根拠にしない。拡張より前に成立した旧証拠だけを、元の条件と用途で参照する。既使用の牌譜は独立評価から除外し、学習に使う許可も示さない（範囲と照合条件は[comment 7780372357](https://github.com/lisbun/lisjong/issues/399#issuecomment-7780372357)） |
| [#368](https://github.com/lisbun/lisjong/issues/368) L2a対Arm Y | 比較・昇格とも完了 | 後続のOverallはArena #583で完了（Heuristic superior）。段階2（L2aへの外部棋譜の追加学習）は未開始で、自動では進めない（[project #74](https://github.com/lisbun/lisjong-project/issues/74)）。今後の学習はlisjongで進める |
| 打牌行動尤度による他家待ち推定（Issueなし） | 研究候補・DEFERRED（[project #84](https://github.com/lisbun/lisjong-project/issues/84#issuecomment-6963636607)） | #285は終了したが、データ量・効果・費用の根拠がないため保留を続ける。#285のselect用seed `933000..933399`とformal test用seedを使わない。新規モデル・学習・seed予約なし |

## 完了した実験の扱い

| 系列 | 固定した結論 | 継続境界 |
| --- | --- | --- |
| L2a模倣 / CALL特徴追加 | #318: 打牌・Chi NOT ESTABLISHED、Pon PARTIAL。#326: NOT-SUPPORTED-DEVELOPMENT | family昇格で模倣結果を変更しない。OFFLINE-EVAL再利用なし |
| R1価値学習 | Arena #550: NOT-PREDICTIVE | 今回実験終了、系列は再開条件付き保留。具体的新仮説なしに作業を割り当てない |
| P1価値学習 | Arena #558: NOT-PREDICTIVE | 今回実験終了、E4へ進まない。系列全体の棄却ではない |
| リーチ下1向聴の押し引き RR / 打点推定版 | #379: RRのみSUPPORTED-DEVELOPMENT（東1局）。Arena #591: 半荘INCONCLUSIVE-DEVELOPMENT。#384: 打点推定版NOT-SUPPORTED-DEVELOPMENT | RRは開発版に指定。#384は昇格させず救済しない。#377 / #379 / #384 / Arena #591の標本を合算しない |
| 有役即聴牌の初副露（#402、親はRR） | [Arena #645](https://github.com/lisbun/lisjong-arena/issues/645#issuecomment-7827368487): **REVIEW-COST**（開発校正。成立14/24 block）。新規24 blockの平均 −3.847 pt/block（SD 10.015）で、優劣は未判定 | 不採用・追加評価なしは、判定とは別の2026-12-22のユーザー判断（[記録](https://github.com/lisbun/lisjong/issues/402#issuecomment-7928800076)）。24 blockへ継ぎ足さない。再検討は新しい仮説・Issue・独立した新標本で行い、別に承認を得る |
| 0004 + Belief-paijia統合候補（#230） | [Arena #423](https://github.com/lisbun/lisjong-arena/issues/423#issuecomment-5891685409): CHAMPION SUPERIOR（正式半荘評価、400半荘。当時の`placement-aware-speed-call`との差 −6.565、95%区間 [−12.004, −1.127]） | 昇格なし。候補全体の結果で、Belief単体の効果や、Beliefなしの合成版との差は分離していない |
| paijia v1 / genbutsu v1 / call-value v1 / H5 | Arena #522: NOT-RECONFIRMED、#526/#536: STOP-LOW-ACTIVATION、#542: STOP-NO-SIGNAL | 既定候補へ戻さず、追加seed・条件緩和で救済しない |

旧#573はSTOP / INVALID・seed RETIRED、#582はCOMMITTED。#588初回はRETIRED、正式分はCOMMITTED。開発比較の#645と#642（S3）もCOMMITTED。使用済みTEST・開発seedは独立評価へ流用しない。#297は[Project #97](https://github.com/lisbun/lisjong-project/issues/97)への集約で終了。
新規対局・学習・seed予約・課金・稼働bot切替・自律loop開始は、この文書整理の範囲外で、承認も示さない。
