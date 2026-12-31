# 公開行動による操作状況の注記

`lisjong.belief.opponent_activity.opponent_activity(events, opponent, through=...)` へ、**当該局だけ**の公開イベントを時系列で渡す。order は全席で一意な非負整数、through はその時点を含む。局が変われば空から始める。順序は入力元で保証し、欠落は影響する各席に GAP として渡す。未来の復帰を過去に適用しない。

- 打牌の出所が観測できるときだけ HAND / TSUMOGIRI を使う。同牌の手出しと区別できないなら AMBIGUOUS。opportunities はこの3種類の合計。GAP は機会数不明。自動・強制と分かる打牌は FORCED。立直宣言は REACH、成立時は REACH_ACCEPTED を渡し、それ以降の打牌を強制扱いにする。鳴き・槓は CALL。接続通知は ONLINE / OFFLINE として別に残す。
- 暫定規則は局頭から全機会ツモ切りなら6連続、能動操作や中断後は8連続で suspected。判別可能なツモ切りだけを連続に数える。短い連続だけなら pending または直前の根拠を維持する。単純な手牌進行でも誤検知し得る。all_from_start は能動操作・強制・欠測・不明を挟まず、1回以上のツモ切りを観測したことを示す。
- HAND / CALL / REACH で active に戻し last_active に記録。明示的な接続通知は last_connection に保存し連続をリセットする。offline は新しい接続通知か能動操作まで維持する。欠落・不明は連続を切り、明示的な offline がなければ uncertain。新しい能動操作や十分な連続で再評価する。
- offline / suspected / uncertain は discount_for_selection が真。その席の危険度低下を選問の加点から外す。悪化の確認・他席の比較・元の予測表示は維持する。短い連続だけでは警戒を弱めない。欠測で局面や予測そのものの確かさが失われた場合は局面ごと保留。自動ロンや復帰があり得るため危険度をゼロにしない。

解析用の注記であり、接続の確定判定、確率の補正、対局方策の変更は行わない。
