"""Core orchestration: reference snapshots, live windows, evaluation.

DriftRadar is usable as a plain library (the benchmark drives it directly)
and is what the FastAPI sidecar wraps.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time

import numpy as np

from driftradar import correction, detectors
from driftradar.config import Settings
from driftradar.logging_utils import get_logger, log_ctx
from driftradar.state import STATE_VALUE, AlertState, AlertStateMachine
from driftradar.windows import CategoricalWindow, NumericWindow

logger = get_logger("driftradar.radar")

PREDICTION_STREAM = "__prediction__"


class RadarError(Exception):
    """Base error for radar misuse."""


class NoReferenceError(RadarError):
    pass


class SchemaError(RadarError):
    pass


class DriftRadar:
    """Holds one reference snapshot and the live sliding windows.

    Thread-safe for the sidecar use case: a lock guards ingestion and
    evaluation. Contention is low because evaluation runs every
    eval_interval rows, not per row.
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self._lock = threading.Lock()
        self._reset_state()

    def _reset_state(self) -> None:
        self._ref_numeric: dict[str, np.ndarray] = {}
        self._ref_categorical: dict[str, dict[str, int]] = {}
        self._ref_predictions: np.ndarray | None = None
        self._windows_numeric: dict[str, NumericWindow] = {}
        self._windows_categorical: dict[str, CategoricalWindow] = {}
        self._window_predictions: NumericWindow | None = None
        self._machines: dict[str, AlertStateMachine] = {}
        self._last_results: dict[str, dict] = {}
        self._rows_seen = 0
        self._rows_since_eval = 0
        self._evaluations = 0
        self._evals_since_snapshot = 0
        self._alarm_transitions = 0
        self._reference_registered_at: float | None = None

    # ------------------------------------------------------------------
    # Reference registration
    # ------------------------------------------------------------------
    def register_reference(
        self,
        numeric: dict[str, list[float]] | None = None,
        categorical: dict[str, list[str]] | None = None,
        predictions: list[float] | None = None,
    ) -> dict:
        """Register the training-time distribution snapshot.

        Numeric features keep a uniform random subsample capped at
        max_reference_sample. Categorical features keep counts only, never
        raw values.
        """
        numeric = numeric or {}
        categorical = categorical or {}
        n_features = len(numeric) + len(categorical)
        if n_features == 0:
            raise SchemaError("reference must contain at least one feature")
        if n_features > self.settings.max_features:
            raise SchemaError(
                f"{n_features} features exceeds max_features={self.settings.max_features}"
            )
        with self._lock:
            self._reset_state()
            rng = random.Random(1729)
            for name, values in numeric.items():
                arr = np.asarray(values, dtype=np.float64)
                arr = arr[np.isfinite(arr)]
                if len(arr) < self.settings.min_window:
                    raise SchemaError(
                        f"numeric reference {name!r} has {len(arr)} finite values, "
                        f"need at least min_window={self.settings.min_window}"
                    )
                if len(arr) > self.settings.max_reference_sample:
                    idx = rng.sample(range(len(arr)), self.settings.max_reference_sample)
                    arr = arr[np.asarray(idx)]
                self._ref_numeric[name] = np.sort(arr)
                self._windows_numeric[name] = NumericWindow(self.settings.window_size)
                self._machines[name] = self._new_machine()
            for name, values in categorical.items():
                if len(values) < self.settings.min_window:
                    raise SchemaError(
                        f"categorical reference {name!r} has {len(values)} values, "
                        f"need at least min_window={self.settings.min_window}"
                    )
                counts: dict[str, int] = {}
                for v in values:
                    counts[str(v)] = counts.get(str(v), 0) + 1
                if len(counts) > self.settings.max_categories:
                    raise SchemaError(
                        f"categorical reference {name!r} has {len(counts)} categories, "
                        f"exceeds max_categories={self.settings.max_categories}"
                    )
                self._ref_categorical[name] = counts
                self._windows_categorical[name] = CategoricalWindow(self.settings.window_size)
                self._machines[name] = self._new_machine()
            if predictions is not None:
                arr = np.asarray(predictions, dtype=np.float64)
                arr = arr[np.isfinite(arr)]
                if len(arr) < self.settings.min_window:
                    raise SchemaError(
                        f"prediction reference has {len(arr)} finite values, "
                        f"need at least min_window={self.settings.min_window}"
                    )
                if len(arr) > self.settings.max_reference_sample:
                    idx = rng.sample(range(len(arr)), self.settings.max_reference_sample)
                    arr = arr[np.asarray(idx)]
                self._ref_predictions = np.sort(arr)
                self._window_predictions = NumericWindow(self.settings.window_size)
                self._machines[PREDICTION_STREAM] = self._new_machine()
            self._reference_registered_at = time.time()
            log_ctx(
                logger, logging.INFO, "reference registered",
                numeric=len(self._ref_numeric), categorical=len(self._ref_categorical),
                predictions=self._ref_predictions is not None,
            )
            return {
                "numeric_features": sorted(self._ref_numeric),
                "categorical_features": sorted(self._ref_categorical),
                "monitors_predictions": self._ref_predictions is not None,
            }

    def _new_machine(self) -> AlertStateMachine:
        return AlertStateMachine(
            self.settings.alarm_consecutive,
            self.settings.clear_consecutive,
            confirm_rows=self._confirm_rows(),
        )

    def _confirm_rows(self) -> int:
        return int(self.settings.confirm_window_fraction * self.settings.window_size)

    @property
    def has_reference(self) -> bool:
        return self._reference_registered_at is not None

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def log_rows(self, rows: list[dict]) -> dict:
        """Ingest a batch of rows: {"features": {...}, "prediction": float}.

        Unknown feature names raise SchemaError. Missing features are allowed
        (sparse rows) and simply do not advance that window. Returns ingestion
        stats plus any state transitions triggered by an evaluation.
        """
        if not self.has_reference:
            raise NoReferenceError("no reference registered, POST /reference first")
        # Validate and convert the whole batch before touching any window, so
        # a bad row rejects the batch atomically instead of half-ingesting it.
        prepared: list[tuple[list[tuple[str, float]], list[tuple[str, str]], float | None]] = []
        for i, row in enumerate(rows):
            numeric_updates: list[tuple[str, float]] = []
            categorical_updates: list[tuple[str, str]] = []
            features = row.get("features") or {}
            for name, value in features.items():
                if name in self._windows_numeric:
                    if value is None:
                        continue
                    try:
                        v = float(value)
                    except (TypeError, ValueError) as exc:
                        raise SchemaError(
                            f"row {i}: numeric feature {name!r} got non-numeric value"
                        ) from exc
                    if np.isfinite(v):
                        numeric_updates.append((name, v))
                elif name in self._windows_categorical:
                    if value is None:
                        continue
                    categorical_updates.append((name, str(value)))
                else:
                    raise SchemaError(f"row {i}: unknown feature {name!r} not in reference")
            pred = row.get("prediction")
            pred_value: float | None = None
            if pred is not None and self._window_predictions is not None:
                try:
                    pred_value = float(pred)
                except (TypeError, ValueError) as exc:
                    raise SchemaError(f"row {i}: prediction is not numeric") from exc
                if not np.isfinite(pred_value):
                    pred_value = None
            prepared.append((numeric_updates, categorical_updates, pred_value))

        transitions: list[dict] = []
        with self._lock:
            for numeric_updates, categorical_updates, pred_value in prepared:
                for name, v in numeric_updates:
                    self._windows_numeric[name].add(v)
                for name, label in categorical_updates:
                    self._windows_categorical[name].add(label)
                if pred_value is not None and self._window_predictions is not None:
                    self._window_predictions.add(pred_value)
                self._rows_seen += 1
                self._rows_since_eval += 1
            evaluated = False
            if self._rows_since_eval >= self.settings.eval_interval:
                transitions = self._evaluate_locked()
                evaluated = True
        return {
            "ingested": len(rows),
            "rows_seen": self._rows_seen,
            "evaluated": evaluated,
            "transitions": transitions,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self) -> list[dict]:
        """Force an evaluation now (also runs automatically every eval_interval)."""
        if not self.has_reference:
            raise NoReferenceError("no reference registered")
        with self._lock:
            return self._evaluate_locked()

    def _evaluate_locked(self) -> list[dict]:
        self._rows_since_eval = 0
        results: list[detectors.DetectorResult] = []
        skipped: list[str] = []
        for name, window in self._windows_numeric.items():
            if len(window) < self.settings.min_window:
                skipped.append(name)
                continue
            cur = window.values()
            res = detectors.ks_numeric(name, self._ref_numeric[name], cur)
            psi = detectors.psi_numeric(self._ref_numeric[name], cur)
            results.append(detectors.DetectorResult(
                feature=res.feature, kind=res.kind, statistic=res.statistic,
                p_value=res.p_value, psi=psi,
            ))
        for name, window in self._windows_categorical.items():
            if len(window) < self.settings.min_window:
                skipped.append(name)
                continue
            results.append(detectors.chi2_categorical(
                name, self._ref_categorical[name], window.counts()
            ))
        if self._window_predictions is not None:
            if len(self._window_predictions) >= self.settings.min_window:
                cur = self._window_predictions.values()
                res = detectors.ks_numeric(
                    PREDICTION_STREAM, self._ref_predictions, cur, kind="prediction"
                )
                psi = detectors.psi_numeric(self._ref_predictions, cur)
                results.append(detectors.DetectorResult(
                    feature=res.feature, kind=res.kind, statistic=res.statistic,
                    p_value=res.p_value, psi=psi,
                ))
            else:
                skipped.append(PREDICTION_STREAM)

        procedure = correction.PROCEDURES[self.settings.correction]
        rejected = procedure([r.p_value for r in results], self.settings.alpha)

        transitions: list[dict] = []
        now = time.time()
        for res, rej in zip(results, rejected, strict=True):
            psi = res.psi if res.psi is not None else 0.0
            breached = bool(rej) or psi >= self.settings.psi_warn
            severe = psi >= self.settings.psi_alarm
            tr = self._machines[res.feature].update(breached, severe, rows_seen=self._rows_seen)
            self._last_results[res.feature] = {
                "feature": res.feature,
                "kind": res.kind,
                "state": tr.current.value,
                "p_value": res.p_value,
                "statistic": res.statistic,
                "psi": psi,
                "rejected": bool(rej),
                "evaluated_at": now,
                "window_rows": self._window_len(res.feature),
            }
            if tr.changed:
                transitions.append({
                    "feature": res.feature, "from": tr.previous.value, "to": tr.current.value,
                })
                if tr.current == AlertState.ALARM:
                    self._alarm_transitions += 1
                log_ctx(
                    logger, logging.WARNING, "alert state transition",
                    feature=res.feature, previous=tr.previous.value, current=tr.current.value,
                    p_value=round(res.p_value, 6), psi=round(psi, 4),
                )
        for name in skipped:
            self._last_results[name] = {
                "feature": name, "state": "INSUFFICIENT_DATA",
                "window_rows": self._window_len(name), "evaluated_at": now,
            }
        self._evaluations += 1
        self._evals_since_snapshot += 1
        if (
            self.settings.snapshot_path
            and self._evals_since_snapshot >= self.settings.snapshot_every_evals
        ):
            self._snapshot_locked()
        return transitions

    def _window_len(self, name: str) -> int:
        if name in self._windows_numeric:
            return len(self._windows_numeric[name])
        if name in self._windows_categorical:
            return len(self._windows_categorical[name])
        if name == PREDICTION_STREAM and self._window_predictions is not None:
            return len(self._window_predictions)
        return 0

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            if not self.has_reference:
                return {"overall": "NO_REFERENCE", "features": {}, "rows_seen": 0}
            states = [m.state for m in self._machines.values()]
            if AlertState.ALARM in states:
                overall = "ALARM"
            elif AlertState.WARN in states:
                overall = "WARN"
            else:
                overall = "OK"
            return {
                "overall": overall,
                "rows_seen": self._rows_seen,
                "evaluations": self._evaluations,
                "alarm_transitions": self._alarm_transitions,
                "correction": self.settings.correction,
                "alpha": self.settings.alpha,
                "features": dict(self._last_results),
            }

    def machine_states(self) -> dict[str, int]:
        """Numeric state per stream for Prometheus gauges (0 OK, 1 WARN, 2 ALARM)."""
        with self._lock:
            return {name: STATE_VALUE[m.state] for name, m in self._machines.items()}

    # ------------------------------------------------------------------
    # Snapshot and restore (sidecar restart survival)
    # ------------------------------------------------------------------
    def _snapshot_locked(self) -> None:
        path = self.settings.snapshot_path
        payload = {
            "version": 1,
            "saved_at": time.time(),
            "rows_seen": self._rows_seen,
            "ref_numeric": {k: v.tolist() for k, v in self._ref_numeric.items()},
            "ref_categorical": self._ref_categorical,
            "ref_predictions": (
                self._ref_predictions.tolist() if self._ref_predictions is not None else None
            ),
            "win_numeric": {k: w.to_list() for k, w in self._windows_numeric.items()},
            "win_categorical": {k: w.to_list() for k, w in self._windows_categorical.items()},
            "win_predictions": (
                self._window_predictions.to_list()
                if self._window_predictions is not None else None
            ),
            "machines": {k: m.to_dict() for k, m in self._machines.items()},
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)
        self._evals_since_snapshot = 0
        log_ctx(logger, logging.INFO, "snapshot written", path=path, rows_seen=self._rows_seen)

    def snapshot(self) -> None:
        if not self.settings.snapshot_path:
            raise RadarError("snapshot_path is not configured")
        with self._lock:
            self._snapshot_locked()

    def restore(self, path: str | None = None) -> bool:
        """Load state from snapshot file. Returns False when no file exists."""
        path = path or self.settings.snapshot_path
        if not path or not os.path.exists(path):
            return False
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        with self._lock:
            self._reset_state()
            for name, values in payload["ref_numeric"].items():
                self._ref_numeric[name] = np.asarray(values, dtype=np.float64)
                self._windows_numeric[name] = NumericWindow(self.settings.window_size)
            for name, counts in payload["ref_categorical"].items():
                self._ref_categorical[name] = {str(k): int(v) for k, v in counts.items()}
                self._windows_categorical[name] = CategoricalWindow(self.settings.window_size)
            if payload.get("ref_predictions") is not None:
                self._ref_predictions = np.asarray(payload["ref_predictions"], dtype=np.float64)
                self._window_predictions = NumericWindow(self.settings.window_size)
            for name, values in payload.get("win_numeric", {}).items():
                self._windows_numeric[name].extend(values)
            for name, values in payload.get("win_categorical", {}).items():
                for v in values:
                    self._windows_categorical[name].add(v)
            if payload.get("win_predictions") and self._window_predictions is not None:
                self._window_predictions.extend(payload["win_predictions"])
            for name, data in payload.get("machines", {}).items():
                self._machines[name] = AlertStateMachine.from_dict(
                    data, self.settings.alarm_consecutive, self.settings.clear_consecutive,
                    confirm_rows=self._confirm_rows(),
                )
            self._rows_seen = int(payload.get("rows_seen", 0))
            self._reference_registered_at = payload.get("saved_at", time.time())
            log_ctx(logger, logging.INFO, "snapshot restored", path=path,
                    rows_seen=self._rows_seen)
        return True
