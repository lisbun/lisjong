"""牌譜の打牌ごとに、本人から見える情報と、正解を作るための完全情報を並べる。

`RecordedDiscard.policy_input`と`activities`だけが予測の入力になる。`full_states`は
相手の実手牌と見逃しの事実を含み、正解作成だけに使う。どちらも、その打牌より前の
記録だけから作る。

見逃しによる振聴・一発・河底の条件は`lisjong-engine`の`project-standard-v1`に合わせる。
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from lisjong.belief.canonical_axes import tile_type_from_index, wind_for_seat
from lisjong.belief.exact_wait_ground_truth import exact_hand_belief_with_waits
from lisjong.belief.opponent_activity import (
    Action,
    Activity,
    Event,
    opponent_activity,
)
from lisjong.belief.ron_legal_ground_truth import (
    MissedRonState,
    RonSeatContext,
    actual_ron_is_legal,
)
from lisjong.deal_in.truth import DealInFullState
from lisjong.hand_evaluation.scoring import RiichiStatus, WinSituation
from lisjong.policy_contract import (
    OwnHandState,
    PlayerPublicState,
    PolicyInput,
    RiichiState,
    RoundState,
    Seat,
    Tile,
    TileType,
)
from lisjong.records.mjai_events import (
    MjaiReplayError,
    UnsupportedReason,
    VisibleEvent,
    VisibleEventKind,
    project_visible_event,
)
from lisjong.records.player_safe import DecisionKind, PlayerSafeRoundState

LIVE_WALL_SIZE = 70
"""配牌の直後に残る、ツモれる牌の数。嶺上ツモでも1枚減る。"""

_RIICHI_STICK = 1000
_CALLS = frozenset(
    {VisibleEventKind.CHI, VisibleEventKind.PON, VisibleEventKind.DAIMINKAN}
)
_KANS = frozenset(
    {VisibleEventKind.DAIMINKAN, VisibleEventKind.ANKAN, VisibleEventKind.KAKAN}
)


@dataclass(frozen=True, slots=True)
class RecordedDiscard:
    """1回の打牌。`activities`と`full_states`は自席を除く席順の3人分。"""

    round_index: int
    event_index: int
    tile: Tile
    tsumogiri: bool
    policy_input: PolicyInput
    activities: tuple[Activity, ...]
    full_states: tuple[DealInFullState, ...]


class _Round:
    """1局の進行。4席それぞれから見える状態と、正解にだけ使う事実を持つ。"""

    def __init__(self, visible: tuple[VisibleEvent, ...]) -> None:
        start = visible[0].start
        if start is None or start.round_start_seat_scores is None:
            raise _missing("start_kyoku has no scores")
        if start.round_start_riichi_sticks is None:
            raise _missing("start_kyoku has no kyotaku")
        self.start = start
        self.states = tuple(PlayerSafeRoundState(seat) for seat in Seat)
        self.scores = list(start.round_start_seat_scores)
        self.sticks = start.round_start_riichi_sticks
        self.declaration_orders: list[int | None] = [None] * 4
        self.double_riichi = [False] * 4
        self.contexts = [
            RonSeatContext(MissedRonState.NONE, RiichiStatus.NONE, False) for _ in Seat
        ]
        self.activity_events: list[Event] = []
        self.rinshan_due = False
        self.drawn_from_rinshan = False
        self.waits: list[tuple[object, frozenset[TileType]] | None] = [None] * 4
        self._apply(visible)

    def _apply(self, visible: tuple[VisibleEvent, ...]) -> None:
        for state, event in zip(self.states, visible, strict=True):
            state.apply(event)

    @property
    def view(self):
        return self.states[0].public_view()

    @property
    def remaining(self) -> int:
        remaining = LIVE_WALL_SIZE - sum(self.view.draw_counts)
        if remaining < 0:
            raise MjaiReplayError(
                UnsupportedReason.EVENT_OUT_OF_ORDER, "more draws than the live wall"
            )
        return remaining

    def _is_last_discard(self) -> bool:
        return self.remaining == 0 and not self.drawn_from_rinshan

    def _record_activity(self, seat: Seat, action: Action, order: int) -> None:
        self.activity_events.append(Event(order, seat, action))

    def _waits_of(self, seat: int) -> frozenset[TileType]:
        state = self.states[seat]
        key = (state.own_concealed_tiles, state.own_melds)
        cached = self.waits[seat]
        if cached is None or cached[0] != key:
            truth = exact_hand_belief_with_waits(*key)
            waits = frozenset(
                tile_type_from_index(index)
                for index, raw in enumerate(truth.wait_probability_raw)
                if raw
            )
            cached = self.waits[seat] = (key, waits)
        return cached[1]

    def _record_missed_rons(
        self, source: Seat, tile: Tile, situation: WinSituation
    ) -> None:
        """この牌でロンできる席を振聴にする。ロンすれば局が終わるので影響しない。"""
        rivers = self.view.discards
        for seat in Seat:
            if seat == source or tile.tile_type not in self._waits_of(seat):
                continue
            state, context = self.states[seat], self.contexts[seat]
            if not actual_ron_is_legal(
                state.own_concealed_tiles,
                state.own_melds,
                tuple(discard.tile for discard in rivers[seat]),
                context,
                winning_tile=tile,
                seat_wind=wind_for_seat(seat, self.start.dealer_seat),
                prevailing_wind=self.start.prevailing_wind,
                situation=situation,
            ):
                continue
            self._set_context(
                seat,
                missed=(
                    MissedRonState.TEMPORARY
                    if context.riichi_status is RiichiStatus.NONE
                    else MissedRonState.RIICHI
                ),
            )

    def _set_context(self, seat: Seat, *, missed=None, riichi=None, ippatsu=None):
        old = self.contexts[seat]
        self.contexts[seat] = RonSeatContext(
            old.missed_ron_state if missed is None else missed,
            old.riichi_status if riichi is None else riichi,
            old.is_ippatsu if ippatsu is None else ippatsu,
        )

    def _clear_temporary(self, seat: Seat) -> None:
        if self.contexts[seat].missed_ron_state is MissedRonState.TEMPORARY:
            self._set_context(seat, missed=MissedRonState.NONE)

    def apply(self, visible: tuple[VisibleEvent, ...], order: int) -> None:
        kind, actor = visible[0].kind, visible[0].actor
        if kind is VisibleEventKind.KAKAN:
            self._record_missed_rons(actor, visible[0].tile, WinSituation.CHANKAN)
        last_discard = kind is VisibleEventKind.DISCARD and self._is_last_discard()
        if kind is VisibleEventKind.REACH_DECLARED:
            view = self.view
            self.double_riichi[actor] = not view.discards[actor] and not any(view.melds)

        self._apply(visible)

        if kind in (VisibleEventKind.SELF_DRAW, VisibleEventKind.OPPONENT_DRAW):
            self._clear_temporary(actor)
            self.drawn_from_rinshan, self.rinshan_due = self.rinshan_due, False
        elif kind is VisibleEventKind.DISCARD:
            self._after_discard(visible[0], last_discard, order)
        elif kind is VisibleEventKind.REACH_DECLARED:
            self._record_activity(actor, Action.REACH, order)
        elif kind is VisibleEventKind.REACH_ACCEPTED:
            self._accept_riichi(actor, order)
        elif kind in _CALLS or kind in _KANS:
            self._record_activity(actor, Action.CALL, order)
            self.rinshan_due = kind in _KANS
            for seat in Seat:
                if self.contexts[seat].is_ippatsu:
                    self._set_context(seat, ippatsu=False)

    def _after_discard(self, event: VisibleEvent, last: bool, order: int) -> None:
        seat = event.actor
        self._clear_temporary(seat)
        if self.contexts[seat].is_ippatsu:
            self._set_context(seat, ippatsu=False)
        riichi = self.view.riichi_states[seat]
        if riichi is RiichiState.ACCEPTED:
            action = Action.FORCED
        else:
            action = Action.TSUMOGIRI if event.tsumogiri else Action.HAND
        self._record_activity(seat, action, order)
        if riichi is RiichiState.DECLARED:
            self.declaration_orders[seat] = self.view.discards[seat][-1].order
        self.drawn_from_rinshan = False
        self._record_missed_rons(
            seat, event.tile, WinSituation.HOUTEI if last else WinSituation.NORMAL
        )

    def _accept_riichi(self, seat: Seat, order: int) -> None:
        if self.declaration_orders[seat] is None:
            raise MjaiReplayError(
                UnsupportedReason.EVENT_OUT_OF_ORDER,
                "reach_accepted before the declaration discard",
            )
        declaration = self.view.discards[seat][-1]
        self.scores[seat] -= _RIICHI_STICK
        self.sticks += 1
        self._record_activity(seat, Action.REACH_ACCEPTED, order)
        self._set_context(
            seat,
            riichi=(
                RiichiStatus.DOUBLE_RIICHI
                if self.double_riichi[seat]
                else RiichiStatus.RIICHI
            ),
            ippatsu=declaration.called_by is None,
        )

    def policy_input(self, seat: Seat) -> PolicyInput:
        snapshot = self.states[seat].snapshot(DecisionKind.TURN)
        view = snapshot.public
        return PolicyInput(
            self_seat=seat,
            round=RoundState(
                round_wind=snapshot.prevailing_wind,
                hand_number=snapshot.hand_number,
                dealer_seat=snapshot.dealer_seat,
                honba=snapshot.honba,
                riichi_sticks=self.sticks,
                dora_indicators=view.dora_indicators,
                live_wall_tiles_remaining=self.remaining,
            ),
            players=tuple(
                PlayerPublicState(
                    score=self.scores[index],
                    discards=view.discards[index],
                    melds=view.melds[index],
                    riichi=view.riichi_states[index],
                    riichi_declaration_discard_order=self.declaration_orders[index],
                )
                for index in Seat
            ),
            own_hand=OwnHandState(
                snapshot.own_concealed_tiles, snapshot.own_drawn_tile
            ),
        )

    def activity(self, opponent: Seat, order: int) -> Activity:
        return opponent_activity(self.activity_events, opponent, through=order)

    def full_state(self, observer: Seat, opponent: Seat) -> DealInFullState:
        view = self.view
        return DealInFullState(
            observer=observer,
            opponent=opponent,
            dealer_seat=self.start.dealer_seat,
            prevailing_wind=self.start.prevailing_wind,
            concealed=tuple(state.own_concealed_tiles for state in self.states),
            melds=view.melds,
            rivers=tuple(
                tuple(discard.tile for discard in river) for river in view.discards
            ),
            dora_indicators=view.dora_indicators,
            is_last_discard=self._is_last_discard(),
            context=self.contexts[opponent],
        )


def _missing(detail: str) -> MjaiReplayError:
    return MjaiReplayError(UnsupportedReason.MISSING_REQUIRED_FIELD, detail)


def recorded_discards(events: Iterable[object]) -> Iterator[RecordedDiscard]:
    """1対局の牌譜を先頭から読み、全席の打牌を記録順に返す。

    壊れた記録は`MjaiReplayError`で止まる。途中まで返した打牌だけを使わないよう、
    呼び出し側は対局単位で最後まで読んでから採用する。
    """
    current: _Round | None = None
    round_index = -1
    for index, event in enumerate(events):
        visible = tuple(project_visible_event(event, seat) for seat in Seat)
        kind = visible[0].kind
        if kind is VisibleEventKind.ROUND_START:
            round_index += 1
            current = _Round(visible)
            continue
        if kind is VisibleEventKind.IGNORED:
            continue
        if current is None:
            raise MjaiReplayError(
                UnsupportedReason.EVENT_OUT_OF_ORDER, "event outside an active round"
            )
        if kind is VisibleEventKind.ROUND_END:
            current = None
            continue
        if kind is VisibleEventKind.DISCARD:
            actor = visible[0].actor
            opponents = tuple(seat for seat in Seat if seat != actor)
            yield RecordedDiscard(
                round_index=round_index,
                event_index=index,
                tile=visible[0].tile,
                tsumogiri=visible[0].tsumogiri,
                policy_input=current.policy_input(actor),
                activities=tuple(current.activity(seat, index) for seat in opponents),
                full_states=tuple(
                    current.full_state(actor, seat) for seat in opponents
                ),
            )
        current.apply(visible, index)


__all__ = ["LIVE_WALL_SIZE", "RecordedDiscard", "recorded_discards"]
