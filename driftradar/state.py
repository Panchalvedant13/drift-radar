"""Alert state machine with hysteresis and evidence confirmation.

Each monitored stream owns one AlertStateMachine. Transitions:

  OK -> WARN     first rejected evaluation (or PSI above the warn band)
  WARN -> ALARM  alarm_consecutive rejected evaluations in a row, AND the
                 breach has persisted across at least confirm_rows fresh rows
                 since WARN was entered
  ALARM/WARN -> OK  clear_consecutive clean evaluations in a row

The consecutive requirements are the hysteresis: one noisy window cannot
page anyone, and one quiet window cannot silence a real alarm.

The confirm_rows requirement exists because sliding windows make consecutive
evaluations statistically dependent: with 250-row batches over a 2000-row
window, two consecutive tests share 87.5 percent of their data, so two
consecutive rejections are close to one rejection counted twice. Requiring
the window to refresh before escalation makes the confirming evidence mostly
independent of the evidence that raised WARN. A severe magnitude signal
(PSI above the alarm band) bypasses confirmation, large real shifts should
page immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AlertState(str, Enum):
    OK = "OK"
    WARN = "WARN"
    ALARM = "ALARM"


STATE_VALUE = {AlertState.OK: 0, AlertState.WARN: 1, AlertState.ALARM: 2}


@dataclass
class Transition:
    previous: AlertState
    current: AlertState

    @property
    def changed(self) -> bool:
        return self.previous != self.current


class AlertStateMachine:
    def __init__(
        self,
        alarm_consecutive: int = 2,
        clear_consecutive: int = 3,
        confirm_rows: int = 0,
    ):
        if alarm_consecutive < 1 or clear_consecutive < 1:
            raise ValueError("hysteresis counts must be >= 1")
        if confirm_rows < 0:
            raise ValueError("confirm_rows must be >= 0")
        self.alarm_consecutive = alarm_consecutive
        self.clear_consecutive = clear_consecutive
        self.confirm_rows = confirm_rows
        self.state = AlertState.OK
        self._breach_streak = 0
        self._clean_streak = 0
        self._warn_entered_at_rows: int | None = None

    def update(self, breached: bool, severe: bool = False,
               rows_seen: int | None = None) -> Transition:
        """Advance the machine with one evaluation outcome.

        breached: the corrected test rejected H0 (or PSI crossed the warn band).
        severe: magnitude signal (PSI above the alarm band) that bypasses
        confirmation.
        rows_seen: total rows ingested so far, used to measure how much fresh
        data arrived since WARN was entered. When None, confirmation is not
        enforced (library callers that do not track rows).
        """
        previous = self.state
        if breached:
            self._breach_streak += 1
            self._clean_streak = 0
            if self.state == AlertState.OK:
                self.state = AlertState.WARN
                self._warn_entered_at_rows = rows_seen
            if self.state == AlertState.WARN:
                streak_met = self._breach_streak >= self.alarm_consecutive
                confirmed = self._confirmation_met(rows_seen)
                if severe or (streak_met and confirmed):
                    self.state = AlertState.ALARM
        else:
            self._clean_streak += 1
            self._breach_streak = 0
            if self._clean_streak >= self.clear_consecutive:
                self.state = AlertState.OK
                self._warn_entered_at_rows = None
        return Transition(previous=previous, current=self.state)

    def _confirmation_met(self, rows_seen: int | None) -> bool:
        if self.confirm_rows == 0 or rows_seen is None:
            return True
        if self._warn_entered_at_rows is None:
            return True
        return rows_seen - self._warn_entered_at_rows >= self.confirm_rows

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "breach_streak": self._breach_streak,
            "clean_streak": self._clean_streak,
            "warn_entered_at_rows": self._warn_entered_at_rows,
        }

    @classmethod
    def from_dict(cls, data: dict, alarm_consecutive: int, clear_consecutive: int,
                  confirm_rows: int = 0):
        machine = cls(alarm_consecutive, clear_consecutive, confirm_rows)
        machine.state = AlertState(data.get("state", "OK"))
        machine._breach_streak = int(data.get("breach_streak", 0))
        machine._clean_streak = int(data.get("clean_streak", 0))
        raw = data.get("warn_entered_at_rows")
        machine._warn_entered_at_rows = int(raw) if raw is not None else None
        return machine
