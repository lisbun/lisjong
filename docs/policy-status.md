# Policy current status

作業順序と未完了Issueの一覧は[研究ロードマップの現在地](research-status.md)を参照。

## Purpose

本書は、`lisjong` が公開する Policy implementation の **current role** を示す repository-owned snapshot である。

```text
lisjong Policy status
    = current interpretation / current snapshot

lisjong-arena evaluation artifact
    = measurement source of truth

bounded GitHub Issue / PR
    = individual work / decision history
```

本書は historical evaluation log ではない。過去 run の数値や全経緯を複製せず、現在の役割と代表的 evidence だけを保持する。Policy strength comparison の規律は Arena-owned の [Policy strength evaluation policy](https://github.com/lisbun/lisjong-arena/blob/main/docs/policy-strength-evaluation.md) を正本とする。

Snapshot date: **2026-11-23**

## Current strength baseline

| Field | Current value |
| --- | --- |
| Arena identity | `placement-aware-speed-call` |
| Implementation class | `PlacementAwareSpeedCallPolicy` |
| Family | placement-aware speed-call heuristic over `targeted-honor-release-terminal-progression` |
| Role | **current Heuristic Champion / current Overall Champion (DIRECT) / heuristic strength baseline (protocol-scoped)** |
| Heuristic-family promotion evidence | Arena #375: `arena-heuristic-candidate-aabb-half-v1` / `4p-red-half` |
| Overall DIRECT evidence | [Arena #583](https://github.com/lisbun/lisjong-arena/issues/583) / [#588 formal-588b](https://github.com/lisbun/lisjong-arena/issues/588#issuecomment-6886499017), `arena-overall-champion-aabb-half-v1` / `4p-red-half` |

`PlacementAwareSpeedCallPolicy` は lisjong-project #80 により current Heuristic Champion へ昇格する。authoritative promotion evidence は Arena #375 であり、lisjong revision `2a9debebdbbe4d10841fa4371a6cf6bf19ce9de1` の exact candidate を exact incumbent `TargetedHonorReleaseTerminalProgressionPolicy` と frozen family-internal protocol `arena-heuristic-candidate-aabb-half-v1` で比較した。

```text
classification          CANDIDATE SUPERIOR
result identity         2936df10acc7d171b73451fe2ef3dd95ddd3d7ae1b626e4479db94c9b6c180e2
```

数値の詳細は下記 [`PlacementAwareSpeedCallPolicy` section](#placementawarespeedcallpolicy--current-heuristic-champion) と Arena #375 を正本とする。評価済み revision は strength evidence のanchorとして保持し、same class name / module pathだけをcontinuityの根拠にはしない。

`targeted-honor-release-terminal-progression` は predecessor Heuristic Champion / historical comparator として残す（Arena #270 / project #67 evidenceは変更しない）。`mechanism-riichi-defense` はさらに前の predecessor Heuristic Champion / historical strength baseline、`yakuhai-call` はさらに前の predecessor / historical anchor として、明示的にlockされたresearch-source roleを維持する。

Overall Champion designationはこの文書では確立せず、project-levelの記録を写す。project #80 completion recordの`INHERITED` designationは、Learning ChampionがArm Yだった時点のhistorical recordである。下記のLearning Champion昇格（project #127）の後、current pair（`placement-aware-speed-call`対exact L2a M1+R1）のdirect cross-family比較[Arena #583](https://github.com/lisbun/lisjong-arena/issues/583) / [#588](https://github.com/lisbun/lisjong-arena/issues/588#issuecomment-6886499017) `formal-588b`が`HEURISTIC CHAMPION SUPERIOR`（`D=mean(L rank−H rank)=+0.4775`、95% `[+0.368, +0.587]`、result identity `5f337edd57e7283db4106b081f39904911c0baa9bb2509057c0841a002b60edc`）となり、ユーザー承認により **current Overall Champion = `placement-aware-speed-call`（Heuristic / DIRECT）** と指定された（正本: [project #69の2026-11-15記録](https://github.com/lisbun/lisjong-project/issues/69#issuecomment-6886584183)）。このdesignationはこのexact pairのDIRECT結果に限る。RiichiLab bot profile、serving default、production deploymentの変更は含まない。

```text
Heuristic Champion promotion
!= migration of locked teacher/source populations
!= Overall Champion designation
!= direct cross-family superiority
!= production/runtime default
```

Arena #211 `Arm Y` / `Arm R` 等のhistorically locked research populationは、このdesignationによってsilent migrationしない。Runtime profile deploymentも引き続き別責務とする。

## Learning Champion — L2a (M1+R1) composite

The exact L2a M1+R1 composite is the **current Learning Champion**
([project #127](https://github.com/lisbun/lisjong-project/issues/127)).
The exact #211 Arm Y is the **predecessor Learning Champion** and remains
reachable through its historical serving binding.

The composite uses the existing deterministic classification and
forced/win/riichi/pass-response guards together with learned discard and call
scorers. It has a formal family-internal **CANDIDATE SUPERIOR** result against
the original Learning Champion #211 Arm Y.

| Field | Promotion binding |
| --- | --- |
| Family | **Learning** (learned M1/R1 scorers affect action ranking) |
| Policy | `L2aPolicy` with immutable `L2aRuntime` (`lisjong.learning.l2a_policy`) |
| Evaluated lisjong revision | `a341257f199e284a3519e17b458e06ced9f04c67` |
| Exact M1 artifact identity | `c976ed4a5cb667c406eb57f5cc79c128b1a221fb9b478f0dd017fcf48bde6e03` |
| Exact R1 artifact identity | `d565713f51a2b9f9cbdd2146bf01cb4bfb13ff859b639de962c74562eaf01efc` |
| Exact M1 file SHA-256 | `manifest.json` `37ddf3b89f9a814341cb3ef067c5faf0322df3fe28df3b321a5e335c21d8bc5c`, `weights.f32` `74bd966ecdfeebee21eb09a53fdbf495d29eb22fcba382115aad53ff2e88ba8c` |
| Exact R1 file SHA-256 | `manifest.json` `70962c2e620326b804eda78402bada06b1405684cb5aa381a438ba232b2367a9`, `weights.f32` `b996ea98c35aec7693e07d23e0fb886c6797f7490b3a2f2833bde16c74f94a13` |
| Serving factory | `lisjong_arena.current_learning_champion:create_current_learning_champion_policy` ([Arena PR #584](https://github.com/lisbun/lisjong-arena/pull/584), merged `589208b11ae57c80a7b1c6c383969a7821367177`); both artifact directories are explicit operator settings and fail closed on mismatch |
| Promotion evidence | [Arena #582](https://github.com/lisbun/lisjong-arena/issues/582#issuecomment-6721820386), 100 seed blocks × six AABB placements = 600 half games, complete and independently verified |
| Main rank difference | `mean_rank_ArmY − mean_rank_L2a = +1.9217`, 95% CI `[+1.8897, +1.9537]`; L2a rank 1.539 vs Arm Y 3.461 |
| Lock/result SHA-256 identity | `e08c8b8129da2f874c507600d2da85e8d099e87788b2797e55505e252f50be21` / `dcb8248a18e447e26ac50c1097a2ec669da33bf3e9a7e845b38e4c4928865607` |
| Previous Learning Champion | exact [#211 Arm Y](https://github.com/lisbun/lisjong-project/issues/54) checkpoint identity `ecb31fc6954095041423fcfc312d0b07f952ce550f5b05f5e94238bcce7bb45e` |

The comparison evaluates the **completed composite Policy**, not imitation
accuracy, either single learned scorer, or the inherent quality of the teacher.
Arm Y's unusually low win rate in this evaluation makes the effect very large,
but does not establish superiority over the Heuristic Champion, in RiichiLab,
or in production. Prior L2a OFFLINE-EVAL conclusions remain unchanged.

This is a **Learning-family promotion only**. The Heuristic Champion remains
`placement-aware-speed-call`. Under [project #69](https://github.com/lisbun/lisjong-project/issues/69),
the historical Overall direct comparison (#281, old Arm Y) and
Heuristic-family inheritance (#80) could not determine the **new pair**. The
fresh direct comparison [Arena #583](https://github.com/lisbun/lisjong-arena/issues/583) /
[#588](https://github.com/lisbun/lisjong-arena/issues/588#issuecomment-6886499017)
was classified `HEURISTIC CHAMPION SUPERIOR`, and the current Overall Champion is
`placement-aware-speed-call` (Heuristic / DIRECT;
[project #69 record](https://github.com/lisbun/lisjong-project/issues/69#issuecomment-6886584183)).
L2a remains the Learning Champion. Historical evidence and predecessor serving
bindings remain intact.

Serving continuity with the evaluated runtime was qualified before the
promotion ([Arena PR #584 evidence](https://github.com/lisbun/lisjong-arena/pull/584#issuecomment-6723252254)):
`a341257f..335ae788` changes documentation, tests and tools only, not `src/`;
the retained M1/R1 files match the #582 lock; and on one machine the new
factory (lisjong `335ae788`) and the evaluated runtime (lisjong `a341257f`)
produce bit-identical classification, candidates, features, scores and actions
on 1,151 fixed development decisions. Against the evaluation-host capture, only
float32 scores differ (max `7.6e-6`), and the evaluated runtime itself shows the
same difference across the two CPUs; no action differs. Serving on another CPU
can therefore still differ from the evaluation host in near-tie decisions.

## Public Policy inventory

`Arena identity` が `—` の Policy は public implementation ではあるが、current Arena `single_round_compare` curated catalog へ登録されていない場合がある。

| Public Policy | Arena identity | Current role | Notes |
| --- | --- | --- | --- |
| `MinimalPolicy` | — | foundational / boundary validation | deterministic total-order selector。strength 目的ではない |
| `ShantenPolicy` | — | foundational comparator | shanten 中心 |
| `UkeirePolicy` | — | foundational comparator | current ukeire を追加 |
| `TwoStepUkeirePolicy` | `two-step` | historical structural baseline / cheap comparator | second-step ukeire まで比較 |
| `GenbutsuDefenseTwoStepUkeirePolicy` | — | component comparator | 被立直時の共通現物優先 |
| `ValueAwareTwoStepUkeirePolicy` | — | component comparator | lightweight value tie-break |
| `HandValueAwareTwoStepUkeirePolicy` | `hand-value-aware` | evaluated component candidate | 役牌・dora・赤dora・軽量 yaku route |
| `FiniteHorizonCompletionPolicy` | `finite-horizon` | component comparator | exact finite-horizon structural search。runtime cost が高い |
| `GenbutsuDefenseFiniteHorizonValueAwarePolicy` | `combined` | predecessor strength baseline / comparator | `yakuhai-call` より前の baseline |
| `GenbutsuDefenseFiniteHorizonHandValueAwarePolicy` | `extended-combined` | historical causal comparator; not promoted | hand-value 拡張。promotion なし |
| `YakuhaiCallGenbutsuDefenseFiniteHorizonHandValueAwarePolicy` | `yakuhai-call` | predecessor strength baseline / historical anchor | conservative Yakuhai call を追加。#211等で明示的にlockされたresearch source としては継続利用 |
| `MechanismRiichiDefenseYakuhaiCallPolicy` | `mechanism-riichi-defense` | **predecessor Heuristic Champion / historical strength baseline** | Arena #217 Gate 2で`yakuhai-call`を上回り初代Heuristic Championとなったが、Arena #270 / project #67で後継へ交代 |
| `OpenHandYakuAwareCallPolicy` | — | **evaluated experimental candidate; inconclusive; not promoted** | Tanyao / Honitsu / Chinitsu-compatible strictly-improving Chi/Pon を追加 |
| `CheapFarGuardOpenHandYakuAwareCallPolicy` | — | **evaluated experimental candidate; inconclusive; not promoted** | selected cheap+far Chi/Pon のみ Pass へ置換 |
| `TerminalShantenProgressionMechanismRiichiDefensePolicy` | — | **evaluated experimental candidate; inconclusive; not promoted** | exact `mechanism-riichi-defense` parentの all-zero completion branch だけを expected terminal shanten 最小化へ置換 |
| `TargetedHonorReleaseTerminalProgressionPolicy` | `targeted-honor-release-terminal-progression` | **predecessor Heuristic Champion / historical comparator** | far closed PUSH / all-zeroのtargeted honor-release conflictだけをexact R5で再判定。Arena #270でexact incumbentにCONFIRMED POSITIVE、project #67で昇格したが、Arena #375 / project #80で後継へ交代 |
| `HandValueTradeoffTargetedHonorReleasePolicy` | — | **experimental candidate; evaluation pending** | predecessor Heuristic Champion `TargetedHonorReleaseTerminalProgressionPolicy` のconfirmed `R5_HONOR_ONLY_SWITCH`を保持し、それ以外のordinary discardへ#175 HandValue v2を合成 |
| `PlacementAwareSpeedCallPolicy` | `placement-aware-speed-call` | **current Heuristic Champion / current Overall Champion (DIRECT) / heuristic strength baseline** | `TargetedHonorReleaseTerminalProgressionPolicy`をexact parentとし、Tanyao / Honitsu route確定型のスピード鳴き、役のない副露手のroute保持打牌、オーラス点数状況mode（トップ目SPEED / 大差ラス目VALUE）を追加（[#199](https://github.com/lisbun/lisjong/issues/199)）。Arena #375の`arena-heuristic-candidate-aabb-half-v1`でexact incumbentに対しCANDIDATE SUPERIOR、project #80で昇格 |
| `PlacementAwareSpeedCallKobalab0004DiscardPolicy` | — | **experimental candidate; evaluation pending; not in strength hierarchy** | current Heuristic Champion `PlacementAwareSpeedCallPolicy`の打牌decisionのうち、候補制限後の`_classify_branch()`がPUSHと分類した攻撃打牌だけ、FiniteHorizon / HandValueAware / 限定R5の比較をkobalab 0004の牌効率（受入最大・paijia / source順、全候補向聴悪化時は最小向聴の候補から比較）へ置き換えた候補。守備・鳴き・立直等はChampionと同じ。強さは未評価（[#226](https://github.com/lisbun/lisjong/issues/226)、[記録](placement-aware-speed-call-kobalab-0004-discard.md)） |
| `PlacementAwareSpeedCallKobalab0004BeliefPaijiaDiscardPolicy` | — | **experimental candidate; evaluation pending; not in strength hierarchy** | 上記0004合成版のPUSH打牌で、paijiaの入力だけを`Kobalab0004BeliefPaijiaPolicy`と同じBelief由来の残余期待枚数（条件付き一様HandBelief）へ替えた別候補。候補制限・向聴数・受入・合成版fallback・非PUSH・非打牌判断は合成版と同じ。一様推定器では差は量子化による同点崩れに限られ、強さの改善は主張しない。後続評価の比較対象は合成版（[#230](https://github.com/lisbun/lisjong/issues/230)、[記録](placement-aware-speed-call-kobalab-0004-belief-paijia-discard.md)） |
| `PlacementAwareSpeedCallSuitedPaijiaTiePolicy` | — (identity案 `placement-aware-speed-call-suited-paijia-tie-v1`) | **experimental candidate (implemented; not evaluated); not promoted** | Championの門前・通常自摸・リーチなし・オーラス外のPUSHで、FH all-zeroかつ限定R5を実行していない打牌のうち、HandValueAwareの5段階で同点の数牌だけを、公開未見枚数のkobalab 0004 paijia最小で選び直す候補（Championの打牌も最小なら維持）。強さ・変更頻度は未評価（[#330](https://github.com/lisbun/lisjong/issues/330)、[仕様](placement-aware-speed-call-suited-paijia-tie.md)） |
| `SingleOpenGenbutsuPlacementAwareSpeedCallPolicy` | — (identity案 `placement-aware-speed-call-single-open-genbutsu-v1`) | **evaluated experimental candidate (development screen); NOT-SUPPORTED-DEVELOPMENT; not promoted** | Championの門前・通常自摸・リーチなし・副露者1人・オーラス特別modeなし・聴牌不可の打牌で、打牌後向聴数が同じで現在受入・retained real value・yaku route valueが下がらない、その副露者の河の現物があればそれへ替える候補（Championの打牌も現物なら維持）。Arena #526は変更頻度不足で終了。[#379](https://github.com/lisbun/lisjong/issues/379)の東1局対比較（6,000局）は標本1,498・平均 −148点・98.33%区間 [−329, +30] で平均が負。半荘の強さは未測定（[#343](https://github.com/lisbun/lisjong/issues/343)、[仕様](single-open-genbutsu-candidate.md)） |
| `KeitenCallPlacementAwareSpeedCallPolicy` | — (identity案 `placement-aware-speed-call-keiten-call-v1`) | **evaluated experimental candidate (development screen); INCONCLUSIVE-DEVELOPMENT; not promoted** | Championの終盤（残り山12枚以下）だけ、Passした鳴きで聴牌になれるなら鳴き（リーチ下は鳴いた後の打牌が共通現物の場合だけ）、副露手の打牌を聴牌維持へ絞る候補。役の有無は見ない。#375の同一局対比較は標本19件（下限20件）で頻度不足により終了。ユーザー承認による別計画の[#379](https://github.com/lisbun/lisjong/issues/379)（東1局6,000局、未使用seed）は標本149・平均 +398点・98.33%区間 [−434, +1,128] で区間が0を含んだ。半荘の強さは未測定（[#375](https://github.com/lisbun/lisjong/issues/375)、[仕様](keiten-call-candidate.md)） |
| `RiichiResponsePlacementAwareSpeedCallPolicy` | — (identityはパラメータ値から生成、`placement-aware-speed-call-riichi-response-v1:…`) | **evaluated experimental candidate family (development screen); 東1局の1局収支はSUPPORTED-DEVELOPMENT、半荘はINCONCLUSIVE-DEVELOPMENT; not promoted** | Championの他家リーチ下・非聴牌・1向聴の打牌で、共通現物があってもdora枚数が閾値以上の門前手は押し、共通現物がなくdora枚数が閾値以下の手は古典的危険度最小へ降りる、パラメータ化した候補。探索空間v1は8候補。#377の東1局対比較で`push-dora-1 / fold-dora-1`を選別し、別seedの確認は平均 +261点・95%区間 [−18, +544]（標本1,062）で区間が0を含んだ（#377の判定はINCONCLUSIVE）。ユーザー承認による別計画の[#379](https://github.com/lisbun/lisjong/issues/379)（東1局6,000局、未使用seed、同じパラメータ）は標本5,167・平均 +210点・95%区間 [+93, +329] で下限が0を上回った。これは東1局・点数平坦・相手Champion 3席の1局収支だけの結果。半荘の開発比較[Arena #591](https://github.com/lisbun/lisjong-arena/issues/591)（engine AABB、K = 500 block・3,000半荘）は平均 +0.85 pt・95%区間 [−0.64, +2.35] で区間が0を含み、INCONCLUSIVE-DEVELOPMENT。Champion変更の根拠にしない（[#377](https://github.com/lisbun/lisjong/issues/377)、[仕様](riichi-response-candidate.md)） |
| `RiichiResponseHandValuePlacementAwareSpeedCallPolicy` | — (identityはパラメータ値から生成、`placement-aware-speed-call-riichi-response-hand-value-v1:…`) | **evaluated experimental candidate family (development screen); 東1局の1局収支はNOT-SUPPORTED-DEVELOPMENT; not promoted** | 上の候補（dora版）と同じゲート・動作で、手の価値をdora枚数の代わりに役を含む打点推定（聴牌した場合のロン点、門前はリーチ込み、副露は役がなければ0、親は子換算）で測り、押し返しの閾値を門前と副露で分ける。探索空間v2は8候補。dora版との東1局対比較で`push-closed-5200 / push-open-none / fold-3900`を選別（平均 +27点）したが、別seed 6,000局の確認は標本2,300・平均 −71点・95%区間 [−248, +107] でNOT-SUPPORTED-DEVELOPMENT。dora版より良いという根拠はない（[#384](https://github.com/lisbun/lisjong/issues/384)、[仕様](riichi-response-hand-value-candidate.md)） |
| `AllLastPlacementRiichiResponsePolicy` | — (identityはパラメータ値から生成、`riichi-response-all-last-placement-v1:…`) | **experimental candidate family (implemented; not evaluated); not promoted** | RR（`RiichiResponsePlacementAwareSpeedCallPolicy`の`push-dora-1 / push-wall-24 / fold-dora-1`）をexact parentとし、オーラス・他家リーチ下・非聴牌・1向聴の打牌で、公開scoreと#384の打点推定・代表的な放銃失点 L から「和了で着順が上がり、どのリーチ者への放銃でも着順が落ちない」なら押し、「和了しても着順が変わらず、いずれかのリーチ者への放銃で着順が落ちる」なら古典的危険度最小へ降りる。発動時はRRの条件を上書きし、発動しなければRRと同じ。探索空間v1は L ∈ {3,900, 8,000} × 規則 {押し, 降り, 両方} の6候補。発動頻度測定・半荘の分岐対比較は未実施（[#387](https://github.com/lisbun/lisjong/issues/387)、[仕様](all-last-placement-riichi-response-candidate.md)） |
| `OneShantenDefensePlacementAwareSpeedCallPolicy` | — | **evaluated experimental candidate; inconclusive; not promoted** | Championの1向聴・現物なしFOLDを、古典的危険度score最小の打牌へ絞る候補（[#234](https://github.com/lisbun/lisjong/issues/234)、[記録](one-shanten-defense-candidate.md)）。Arena #436はINCONCLUSIVE。#236段階2の開発比較では放銃支出は減ったがD平均が負で、まとめた候補には含めない |
| `ClassicalAttackLimitedMawashiPolicy` | — | **evaluated experimental candidate (development comparison); not included; not promoted** | Championの単独リーチ・門前・1向聴・現物なしFALLBACKだけ、C0比で向聴・受け入れ・FH mass・手牌価値proxyの低下を制限した候補の中から、古典的危険度scoreが最小の打牌を選ぶ比較版（[#249](https://github.com/lisbun/lisjong/issues/249)、[記録](attack-limited-mawashi-candidate.md)）。開発比較（主比較900半荘・別相手構成600半荘）ではD平均が負で、まとめた候補には含めない |
| `PassedTileGenbutsuPlacementAwareSpeedCallPolicy` | — | **evaluated experimental candidate (development); INCONCLUSIVE-DEVELOPMENT; not promoted** | Championの単独リーチ・非聴牌FOLDの打牌で、リーチ者の確定安全牌（河＋リーチ後に通った牌）を現物として使う候補（[#312](https://github.com/lisbun/lisjong/issues/312)、[仕様](passed-tile-genbutsu-candidate.md)）。Arena #503の半荘比較は採用条件未達。[#379](https://github.com/lisbun/lisjong/issues/379)の東1局対比較（6,000局）は標本4,840・平均 +62点・98.33%区間 [−24, +149] で区間が0を含んだ。RiichiLabは規則が未確認のため適用対象に含めない |
| `RiichiWaitAttackLimitedMawashiPolicy`（`lisjong.learning.riichi_wait_mawashi_policy`） | — | **evaluated experimental candidate (development comparison); not included; not promoted** | 上と同じゲート・攻撃制限で、危険度だけを#245の構造的待ち確率の推定に替えた候補。モデルは#245で選択を固定した`selection.json`をSHA-256照合して読む（[#249](https://github.com/lisbun/lisjong/issues/249)、[記録](attack-limited-mawashi-candidate.md)）。開発比較（主比較900半荘・別相手構成600半荘）ではD平均が負で、まとめた候補には含めない |
| `TenpaiPushFoldPolicy`（`lisjong.learning.tenpai_push_fold_policy`） | — | **evaluated experimental candidate (development comparison); not passed; not promoted** | 単独リーチ下・自分未リーチ・聴牌の判断（リーチ宣言と打牌）で、Championの行動と、ロン合法確率が最小の打牌を比較式`V`で比べ、`V`が大きいときだけ降りる。それ以外はChampionの決定を返す。待ちモデル（#245）と表（#292）をSHA-256照合して読む（[#289](https://github.com/lisbun/lisjong/issues/289)、[設計・仕様・結果](tenpai-push-fold-design.md)）。開発比較（主比較1,500半荘・別相手構成1,200半荘、[#290](https://github.com/lisbun/lisjong/issues/290)）では、最初に打牌を替えた局の局収支差の平均が主比較で+398点、別相手構成で−51点で、事前登録の規則では不通過。区間はすべて0を含む |
| `TenpaiPushFoldPairPolicy`（`lisjong.learning.tenpai_push_fold`） | — | **paired-comparison source tool; not a candidate; not in strength hierarchy** | 指定した1つのゲート判断（単独リーチ下・自分未リーチ・聴牌）だけで降りる候補`a_fold`を切り、それ以外はChampionの決定をそのまま返す。同じ局面からの押す／降りる対比較sourceの生成にだけ使う（[#288](https://github.com/lisbun/lisjong/issues/288)、[契約](tenpai-push-fold-source.md)、[設計](tenpai-push-fold-design.md)） |
| `KanCoverageYakuhaiCallPolicy` | — | **HandBelief Stage 3 augmentation source; not in strength hierarchy** | kan / rinshan coverage 用 deterministic source |
| `Kobalab0004ReferencePolicy` | — (lisjong identity `kobalab-0004-tile-efficiency-reference-v1`) | **external documented reference; not in strength hierarchy** | kobalab/majiang-ai legacy 0004 の選択規則を lisjong exact shanten へ適用した参照実装（鳴きなし・聴牌即リー・オリなし）。upstream との全局面の行動同値性は主張せず、評価結果はこの移植 Policy の成績として扱う（原実装・RiichiLab「牌効率くん」の成績ではない）。詳細は [kobalab 0004 reference](kobalab-0004-reference.md)（[#211](https://github.com/lisbun/lisjong/issues/211)） |
| `Kobalab0004BeliefPaijiaPolicy` | — (lisjong identity `kobalab-0004-tile-efficiency-belief-paijia-v1`) | **adoption-preparation variant; not evaluated; not in strength hierarchy** | 0004参照Policyのpaijia入力だけを`NonPlayerHiddenBelief`（条件付き一様HandBelief）由来の残余期待枚数へ替えた版。受入・立直・槓等は参照版と同じ。一様推定器では参照版とほぼ共通比率で、差は量子化による同点崩れに限られる。詳細は [kobalab 0004 profile / optimization / Belief paijia](kobalab-0004-belief-paijia.md)（[#218](https://github.com/lisbun/lisjong/issues/218)） |

`current role` は Policy-strength / research management 上の位置づけであり、public API stability、deprecation、runtime profile assignment を表さない。

## Recent bounded call-policy evidence

### `OpenHandYakuAwareCallPolicy`

Arena #196 の fresh bounded screen では `yakuhai-call` に対して **INCONCLUSIVE** だった。したがって、open-yaku call 拡張は baseline を置き換えていない。

Representative reference: [Arena #196](https://github.com/lisbun/lisjong-arena/issues/196)

### `CheapFarGuardOpenHandYakuAwareCallPolicy`

`OpenHandYakuAwareCallPolicy` を exact parent とし、selected call が conservative に `cheap AND far` の場合だけ Pass へ置換する bounded hypothesis を検証した。

Fresh 400-game screen の formal outcome は:

```text
CHEAP-FAR GUARD INCONCLUSIVE
```

positive mean direction は観測されたが locked 95% interval が zero を跨いだため、promotion も `yakuhai-call` との follow-up strength comparison も開始していない。

Representative reference: [lisjong #161 final result](https://github.com/lisbun/lisjong/issues/161#issuecomment-5622890134)

## `TerminalShantenProgressionMechanismRiichiDefensePolicy` — evaluated broad progression candidate

then-current promoted baseline `MechanismRiichiDefenseYakuhaiCallPolicy` を exact parent とし、FiniteHorizon completion mass が全 root discard candidate で 0 の通常打牌 branch を horizon=3 の exact adaptive expected-terminal-shanten progression へ置換した broad hypothesis である。

Arena #252 では exact #170 semantics を変更せず、100 paired seed blocks / 400 games per arm の passive-x3 development evaluationを実施した。

```text
mean paired score delta  +123
95% interval             [-118.957642, +364.957642]
classification           PROGRESSION DEVELOPMENT INCONCLUSIVE
```

したがって broad progression candidate は `mechanism-riichi-defense` を置き換えておらず、result-drivenなseed追加・horizon変更・objective変更も行っていない。

Representative evidence: [Arena #252 final result](https://github.com/lisbun/lisjong-arena/issues/252#issuecomment-5664824746)

## `TargetedHonorReleaseTerminalProgressionPolicy` — predecessor Champion evidence

Arena #256 で broad #169 のdisagreementが特定のshapeへ集中したことを受け、#174はexact parentを変更せず、far closed PUSH / all-zeroの限定された suited-discard / honor-release conflictだけをexact R5で再判定する。

Arena #263の100-block development populationはINCONCLUSIVEだったためconfirmation observationには使用せず、Arena #270で unchanged candidate を exact incumbent `mechanism-riichi-defense` と fresh independent 2,200 paired seed blocksで評価した。

```text
seed blocks             2,200
games                   17,600
mean paired delta       +49.54545454545455
sample SD               830.1450958429708
SE                      17.698752911281826
95% interval            [+14.855898839342167, +84.23501025156693]
classification          TARGETED HONOR-RELEASE CONFIRMED POSITIVE
paired result identity  04cc12834b25365e3146dde64115162378b329117ba007dd368abb1affcb95dc
```

Project #67では、このexact lineageを次のHeuristic Championへ昇格した（その後 Arena #375 / project #80 で `PlacementAwareSpeedCallPolicy` へ交代し、現在は predecessor Heuristic Champion / historical comparator）。

```text
Heuristic Champion
targeted-honor-release-terminal-progression
TargetedHonorReleaseTerminalProgressionPolicy
```

このfamily designationはcontrolled evidenceのscopeに限定する。Overall Champion、hanchan superiority、RiichiLab superiority、production deployment、universal Mahjong superiorityは確立しない。

Evaluated strength revision は `f29d129c67e5232d06563c6e457754377734ed14`。current-main semantic continuity は、#177 / PR #178 の明示的 behavior-preserving extraction と、terminal-progression Policyを含む byte-identical deterministic before/after harnessによって確認する。

Implementation hypothesis: [lisjong #174](https://github.com/lisbun/lisjong/issues/174)  
Promotion evidence: [Arena #270](https://github.com/lisbun/lisjong-arena/issues/270)  
Champion governance: [lisjong-project #67](https://github.com/lisbun/lisjong-project/issues/67)

## `PlacementAwareSpeedCallPolicy` — current Heuristic Champion

[#199](https://github.com/lisbun/lisjong/issues/199) / PR #202（merge commit `2a9debebdbbe4d10841fa4371a6cf6bf19ce9de1`）で追加した、当時のcurrent Heuristic Champion `TargetedHonorReleaseTerminalProgressionPolicy` をexact parentとするcandidateである。オーラス点数状況modeは1局評価では発動しないため、#202の1局development screen（INCONCLUSIVE）はPolicy全体の評価とみなさない。

Arena #375では、exact lisjong revision `2a9debebdbbe4d10841fa4371a6cf6bf19ce9de1` のcandidateと当時のcurrent Heuristic Championを、frozen family-internal protocol `arena-heuristic-candidate-aabb-half-v1`（`4p-red-half`、AABB 4 rotations / seed、primary metric = ウマオカ込み最終スコア: 25000/30000、uma +30/+10/-10/-30、oka +20）で比較した。

```text
protocol                arena-heuristic-candidate-aabb-half-v1
seed blocks             100
hanchan                 400
mean D                  +5.6125
sample SD               17.87341802705059
SE                      1.787341802705059
95% interval            [+2.109310066698084, +9.115689933301915]
block signs (+ / 0 / -) 44 / 32 / 24
classification          CANDIDATE SUPERIOR
result identity         2936df10acc7d171b73451fe2ef3dd95ddd3d7ae1b626e4479db94c9b6c180e2
```

remoteのclassification / result identityはlocal strict verificationと一致し、artifact SHA-256 verificationもpassした。

Arena #375の記録自体は評価結果だけを表し、Champion promotion / governanceはArena protocolの外にある。この結果をpromotion evidenceとして、lisjong-project #80で `PlacementAwareSpeedCallPolicy` を current Heuristic Champion へ昇格した。

```text
Heuristic Champion
placement-aware-speed-call
PlacementAwareSpeedCallPolicy
```

このfamily designationはfamily-internalな半荘controlled evidenceのscopeに限定する。Overall Champion、direct cross-family superiority、RiichiLab superiority、production deploymentは確立しない。Overall designationの扱いはproject #80 completion recordを正本とする。

- Implementation hypothesis: [lisjong #199](https://github.com/lisbun/lisjong/issues/199)
- Evaluation evidence: [Arena #375](https://github.com/lisbun/lisjong-arena/issues/375)
- Status update: [lisjong #204](https://github.com/lisbun/lisjong/issues/204), [lisjong #207](https://github.com/lisbun/lisjong/issues/207)
- Champion governance: [lisjong-project #80](https://github.com/lisbun/lisjong-project/issues/80)

## `MechanismRiichiDefenseYakuhaiCallPolicy` — predecessor Champion evidence

`MechanismRiichiDefenseYakuhaiCallPolicy` は predecessor baseline `yakuhai-call` を parent とする bounded riichi-defense heuristic である。

Historical status:

```text
implementation         COMPLETE / merged
Gate 1                 INCONCLUSIVE / Gate 2 eligible (Arena #216)
Gate 2                 CONFIRMED POSITIVE (Arena #217)
protocol scope         ABBB / 4p-red-single
Arena curated alias    mechanism-riichi-defense (Arena #219)
Champion role          predecessor Heuristic Champion after project #67
```

Arena #217 (10,000 games, strict artifact readback / canonical re-aggregation / provenance validation済み) は次を確定した。

```text
mean delta      +109.2
95% interval    [+73.0, +145.5]
```

このhistorical resultは初代Heuristic Champion establishment (#66) の根拠となった。Arena #270 / project #67で後継が昇格した後も、`mechanism-riichi-defense` はpredecessor / historical comparatorとして保持する。

Implementation / original hypothesis: [lisjong #163](https://github.com/lisbun/lisjong/issues/163)

## `KanCoverageYakuhaiCallPolicy` — training coverage role

`KanCoverageYakuhaiCallPolicy` は strength 改善を目的としない HandBelief training-population source である。

```text
kan-capable coverage source
!= stronger Policy
!= current strength baseline
!= production recommendation
```

Current Stage 3 recipe:

```text
primary source       yakuhai-call
augmentation source  KanCoverageYakuhaiCallPolicy
augmentation         12.5% of seat slots
construction         at most 1 coverage-source seat / hanchan
seat balancing       canonical E/S/W/N balanced
split semantics      whole hanchan / TRAIN + VALIDATION / formal TESTなし
```

これは Policy strength ranking ではなく、HandBelief population design である。Current HandBelief research state は project-wide parent [lisjong-project #36](https://github.com/lisbun/lisjong-project/issues/36) を参照する。

## Learned Policy research is separate from public Policy status

Arena の Behavior Cloning / Offline Q 等は experiment-local research であり、その checkpoint / adapter は public Policy inventory へ自動昇格しない。

```text
Arena experiment-local model / checkpoint
!= lisjong public Policy
!= current strength baseline
!= production Policy
```

Current Learned Policy research は P8 の **data scale / data source** 軸まで進んでいる。

```text
Arena #190  COMPLETE — same-source data-scale signal
Arena #170  COMPLETE — bounded RiichiLab strong-bot corpus acquisition
Arena #203  COMPLETE — player-safe reconstruction / supervision qualification
Arena #211  CURRENT  — matched flat-BC RiichiLab source pilot
```

この研究進捗は current strength baseline を変更しない。Arena #211 は `Arm Y`（exact retained `yakuhai-call` source）を引き続き明示的に固定しており、今回の strength baseline promotion はこの locked research source population を移行しない。stable AI semantics / production Policy へ昇格する場合は、Arena experiment-local ownership から `lisjong` stable contract への promotion boundary を別途明示する。

Parent roadmap: [lisjong-project #45](https://github.com/lisbun/lisjong-project/issues/45)

## Representative evidence

| Policy / role | Representative reference |
| --- | --- |
| `yakuhai-call` predecessor / historical anchor | [lisjong #121 Gate 2 decision](https://github.com/lisbun/lisjong/issues/121#issuecomment-5471486662) |
| `combined` predecessor baseline | [lisjong #121 historical promotion evidence](https://github.com/lisbun/lisjong/issues/121#issuecomment-5462935934) |
| `extended-combined` not promoted | [lisjong #121 bounded Gate 1 decision](https://github.com/lisbun/lisjong/issues/121#issuecomment-5466162346) |
| `PlacementAwareSpeedCallPolicy` current Heuristic Champion | [lisjong-arena #375](https://github.com/lisbun/lisjong-arena/issues/375) — `arena-heuristic-candidate-aabb-half-v1` CANDIDATE SUPERIOR (result identity `2936df10acc7d171b73451fe2ef3dd95ddd3d7ae1b626e4479db94c9b6c180e2`); [lisjong-project #80](https://github.com/lisbun/lisjong-project/issues/80) — family promotion governance |
| `TargetedHonorReleaseTerminalProgressionPolicy` predecessor Heuristic Champion | [lisjong-arena #270](https://github.com/lisbun/lisjong-arena/issues/270) — independent confirmation CONFIRMED POSITIVE; [lisjong-project #67](https://github.com/lisbun/lisjong-project/issues/67) — family promotion governance |
| `MechanismRiichiDefenseYakuhaiCallPolicy` predecessor Heuristic Champion | [lisjong-arena #217](https://github.com/lisbun/lisjong-arena/issues/217) — Gate 2 CONFIRMED POSITIVE; [lisjong-project #66](https://github.com/lisbun/lisjong-project/issues/66) — initial Heuristic Champion establishment; [lisjong-arena #219](https://github.com/lisbun/lisjong-arena/issues/219) — curated alias |
| `OpenHandYakuAwareCallPolicy` | [Arena #196](https://github.com/lisbun/lisjong-arena/issues/196) — bounded strength inconclusive |
| `CheapFarGuardOpenHandYakuAwareCallPolicy` | [lisjong #161](https://github.com/lisbun/lisjong/issues/161#issuecomment-5622890134) — `CHEAP-FAR GUARD INCONCLUSIVE` |
| `TerminalShantenProgressionMechanismRiichiDefensePolicy` | [lisjong #169](https://github.com/lisbun/lisjong/issues/169) — experimental candidate; strength evaluation blocked on exact-safe performance work |
| `KanCoverageYakuhaiCallPolicy` | [Arena #146](https://github.com/lisbun/lisjong-arena/issues/146), [#148](https://github.com/lisbun/lisjong-arena/issues/148), [#150](https://github.com/lisbun/lisjong-arena/issues/150) |

Historical measurement numbers belong in the corresponding Issue / immutable Arena artifact rather than this snapshot.

## Status update workflow

```text
concrete stable Policy work
    -> bounded lisjong Issue / implementation PR

experiment-local ML / diagnostic work
    -> bounded lisjong-arena research Issue / artifact

strength evaluation
    -> bounded lisjong-arena Issue / Arena artifact / decision

current interpretation changed
    -> update this snapshot
```

Do not create a long-lived Policy-strength tracking Issue merely because a future candidate exists。Negative / inconclusive evidence remains historical evidence; it does not need to be copied into this document beyond the current role it establishes。
