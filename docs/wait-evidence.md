# 打牌前の未見枚数で待ちを絞る

`lisjong.belief.wait_evidence.explain_wait_shapes(state, candidate, opponent)` は自分の打牌判断の PolicyInput、自手中の Tile（赤を区別）、相手の Seat を取る。通常の赤各1枚・4人打ちを前提とする。解析専用で打牌方策には接続しない。

- 自手（ツモ牌込み）、河（鳴かれた牌込み）、副露の手出し部分、ドラ表示牌を既存の tile_conservation で集計する。候補は自手に含めたまま数える。unseen は山と他家手牌等を合わせた未見枚数。
- 通常形は wait_shape_support の必要条件を使う。ryanmen_low_side は候補が両面の低い側、high_side は高い側。3の12待ちと7の89待ちは辺張にだけ分類する。4面子が公開済みなら単騎だけを検討する。
- 各形の needs は必要な基礎牌種、必要枚数、未見枚数。reason は rank（牌種や数字で不可）、no_meld_slot（面子枠なし）、shortage（必要枚数不足）、meld（暗槓を含む面子公開済み）、pairs（別種の対子不足）。七対子は対象牌1枚のほか6種の対子、国士単面は他の12種すべてとそのうち1種の重なり、十三面は全13種を要する。追加対子は pairs_needed と pair_options で示す。
- reason が None の形を remaining_shapes に残す。例えば七萬4枚、八萬3枚（候補込み）なら八萬は単騎と七対子の単騎が残り得る。未見1枚を相手が持つ可能性がある。手牌全体の実現性、役、振聴、ロン可否、放銃確率は判断しない。
- 局面の完全性は呼出側で保証する。観測が欠落した場合や TypeError / ValueError が出た場合は解説を保留する。候補不在、河と副露の不一致、在庫矛盾などを安全の根拠にしない。
