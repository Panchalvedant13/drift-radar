"""Alert state machine with hysteresis.

Each monitored stream owns one AlertStateMachine. Transitions:

  OK -> WARN     first rejected evaluation (or PSI above the warn band)
  WARN -> ALARM  alarm_consecutive rejected evaluations in a row
  ALARM/WARN -> OK  clear_consecutive clean evaluations in a row

The consecutive requirements are the hysteresis: one noisy window cannot
page anyone, and one quiet window cannot silence a real alarm.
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
    def __init__(self, alarm_consecutive: int = 2, clear_consecutive: int = 3):
        if alarm_consecutive < 1 or clear_consecutive < 1:
            raise ValueError("hysteresis counts must be >= 1")
        self.alarm_consecutive = alarm_consecutive
        self.clear_consecutive = clear_consecutive
        self.state = AlertState.OK
        self._breach_streak = 0
        self._clean_streak = 0

    def update(self, breached: bool, severe: bool = False) -> Transition:
        """Advance the machine with one evaluation outcome.

        breached: the corrected test rejected H0 (or PSI crossed the warn band).
        severe: magnitude signal (PSI above the alarm band) that can fast-track
        escalation without waiting for the full consecutive count.
        """
        previous = self.state
        if breached:
            self._breach_streak += 1
            self._clean_streak = 0
            if self.state == AlertState.OK:
                self.state = AlertState.WARN
            if self._breach_streak >= self.alarm_consecutive or (
                severe and self.state == AlertState.WARN
            ):
                self.state = AlertState.ALARM
        else:
            self._clean_streak += 1
            self._breach_streak = 0
            if self._clean_streak >= self.clear_consecutive:
                self.state = AlertState.OK
        return Transition(previous=previous, current=self.state)

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "breach_streak": self._breach_streak,
            "clean_streak": self._clean_streak,
        }

    @classmethod
    def from_dict(cls, data: dict, alarm_consecutive: int, clear_consecutive: int):
        machine = cls(alarm_consecutive, clear_consecutive)
        machine.state = AlertState(data.get("state", "OK"))
        machine._breach_streak = int(data.get("breach_streak", 0))
        machine._clean_streak = int(data.get("clean_streak", 0))
        return machine
