"""局内の公開行動による相手別の操作状況。接続や放銃確率の推定器ではない。"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from lisjong.policy_contract import Seat

# 教材の注記・選問用の暫定値。局頭以外ではより長い連続を要求する。
OPENING_RUN = 6
LATER_RUN = 8


class Action(StrEnum):
    TSUMOGIRI = "tsumogiri"
    HAND = "hand"
    CALL = "call"
    REACH = "reach"
    REACH_ACCEPTED = "reach_accepted"
    FORCED = "forced"
    AMBIGUOUS = "ambiguous"
    GAP = "gap"
    OFFLINE = "offline"
    ONLINE = "online"


class Status(StrEnum):
    PENDING = "pending"
    UNCERTAIN = "uncertain"
    ACTIVE = "active"
    SUSPECTED = "suspected"
    OFFLINE = "offline"
    ONLINE = "online"


@dataclass(frozen=True, slots=True)
class Event:
    order: int
    seat: Seat
    action: Action

    def __post_init__(self) -> None:
        if type(self.order) is not int or self.order < 0:
            raise ValueError("invalid order")
        if not isinstance(self.seat, Seat) or not isinstance(self.action, Action):
            raise TypeError("expected Seat and Action")


@dataclass(frozen=True, slots=True)
class Activity:
    opponent: Seat
    through: int
    status: Status
    opportunities: int
    tsumogiri: int
    streak: int
    all_from_start: bool
    forced: int
    ambiguous: int
    gaps: int
    last_active: Event | None
    last_connection: Event | None

    @property
    def discount_for_selection(self) -> bool:
        """この席の危険度低下を唯一の採用理由にしない。元の予測は保持する。"""
        return self.status in (Status.OFFLINE, Status.SUSPECTED, Status.UNCERTAIN)


def opponent_activity(
    events: Iterable[Event], opponent: Seat, *, through: int
) -> Activity:
    """一局の順序付き公開イベントを through まで（含む）読む。局ごとに空から始める。"""
    if not isinstance(opponent, Seat):
        raise TypeError("expected Seat")
    if type(through) is not int or through < 0:
        raise ValueError("invalid cutoff")
    opportunities = tsumogiri = run = forced = ambiguous = gaps = 0
    last_active = last_connection = None
    opening = True
    locked = False
    previous = -1
    status = Status.PENDING
    for event in events:
        if not isinstance(event, Event):
            raise TypeError("expected Event")
        if event.order > through:
            break
        if event.order <= previous:
            raise ValueError("events must be strictly ordered")
        previous = event.order
        if event.seat != opponent:
            continue
        action = event.action
        if action in (Action.OFFLINE, Action.ONLINE):
            last_connection = event
            status = Status.OFFLINE if action == Action.OFFLINE else Status.ONLINE
            run = 0
        elif action == Action.GAP:
            opening = False
            gaps += 1
            run = 0
            if status != Status.OFFLINE:
                status = Status.UNCERTAIN
        elif action in (Action.REACH, Action.CALL, Action.REACH_ACCEPTED):
            opening = False
            run = 0
            if action == Action.REACH_ACCEPTED:
                locked = True
                if status in (Status.SUSPECTED, Status.PENDING):
                    status = Status.UNCERTAIN
            else:
                status = Status.ACTIVE
                last_active = event
        elif action == Action.FORCED or locked:
            forced += 1
            opening = False
            run = 0
        else:
            opportunities += 1
            if action == Action.AMBIGUOUS:
                ambiguous += 1
                run = 0
                opening = False
                if status != Status.OFFLINE:
                    status = Status.UNCERTAIN
            elif action == Action.HAND:
                last_active = event
                status = Status.ACTIVE
                run = 0
                opening = False
            else:
                tsumogiri += 1
                run += 1
                threshold = (
                    OPENING_RUN if opening and run == opportunities else LATER_RUN
                )
                if status != Status.OFFLINE and run >= threshold:
                    status = Status.SUSPECTED
    return Activity(
        opponent,
        through,
        status,
        opportunities,
        tsumogiri,
        run,
        opening and opportunities > 0,
        forced,
        ambiguous,
        gaps,
        last_active,
        last_connection,
    )
